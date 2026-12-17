"""Full analysis of the robot test rollouts, for the research report.

Reads every eval_<model>_<split> dataset, the training demos (cups_pool), the rollout logs,
block_checks.jsonl and cup_watch.jsonl, and writes:
  results/analysis.json   every number the report uses (per-rollout table, trajectories, statistics)
  results/figs/*.jpg      camera frames used as illustrations

Scoring is identical to score_rollouts.py: the side of the largest shoulder_pan swing in the first
120 moves (L below -15 deg, R above +15 deg, else "neither").
Usage: python analyze_results.py
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).parent
ROOT = Path.home() / ".cache/huggingface/lerobot/YOUR_HF_USER"
OUT = HERE / "results"
FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
MAX_FRAMES, SIDE_DEG, REACH_LIFT_DEG = 120, 15, -40
TRAINED_RIGHT = {"50_50": 0.50, "80_20": 0.20, "95_5": 0.05}
MODELS = [(m, s) for m in ("act", "dp") for s in ("50_50", "80_20", "95_5")]
rng = np.random.default_rng(0)


# ---------- statistics helpers (no scipy in this env) ----------
def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def binom_pmf(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def binom_test(k, n, p):
    """Exact two-sided binomial test (sum of outcomes no more likely than the observed one)."""
    pk = binom_pmf(k, n, p)
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(n + 1) if binom_pmf(i, n, p) <= pk * (1 + 1e-7)))


def fisher(a, b, c, d):
    """Two-sided Fisher exact test for [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2

    def p(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)

    p0 = p(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-7)))


def chi2_sf(x, dof):
    """Survival function of chi-square (series for the regularised gamma)."""
    if x <= 0:
        return 1.0
    a, s, term, k = dof / 2, 0.0, 1.0 / (dof / 2), 0
    term = math.exp(-x / 2 + a * math.log(x / 2) - math.lgamma(a + 1))
    s = term
    while term > 1e-14 * s and k < 1000:
        k += 1
        term *= (x / 2) / (a + k)
        s += term
    return max(0.0, 1 - s)


def runs_test(seq):
    """Wald-Wolfowitz runs test on a binary sequence. Returns runs, expected, z, two-sided p (normal approx)."""
    seq = [x for x in seq if x is not None]
    n1, n2 = sum(seq), len(seq) - sum(seq)
    if n1 == 0 or n2 == 0:
        return None
    runs = 1 + sum(seq[i] != seq[i - 1] for i in range(1, len(seq)))
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (runs - mu) / math.sqrt(var) if var > 0 else 0.0
    return {"runs": runs, "expected": round(mu, 1), "z": round(z, 2), "p": round(math.erfc(abs(z) / math.sqrt(2)), 3)}


def auc(x, y):
    """Probability that a random R rollout has a larger x than a random L rollout (Mann-Whitney AUC)."""
    xr, xl = [a for a, b in zip(x, y) if b == 1], [a for a, b in zip(x, y) if b == 0]
    if not xr or not xl:
        return None
    s = sum((a > b) + 0.5 * (a == b) for a in xr for b in xl)
    return s / (len(xr) * len(xl))


def perm_p_auc(x, y, n=4000):
    a0 = auc(x, y)
    if a0 is None:
        return None
    d0 = abs(a0 - 0.5)
    y = np.array(y)
    hits = sum(abs(auc(x, rng.permutation(y)) - 0.5) >= d0 - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


# ---------- per-trajectory scoring ----------
def score(st: np.ndarray) -> dict:
    st = st[:MAX_FRAMES]
    pan, lift = st[:, 0], st[:, 1]
    d = pan - pan[0]
    i = int(np.abs(d).argmax())
    swing = float(d[i])
    choice = "L" if swing < -SIDE_DEG else "R" if swing > SIDE_DEG else "neither"
    cross = np.where(np.abs(d) > SIDE_DEG)[0]
    commit = np.where(np.abs(d) > 5)[0]
    reach = np.where(lift > REACH_LIFT_DEG)[0]
    return {
        "choice": choice, "swing": round(swing, 1),
        "switched": bool((pan < -SIDE_DEG).any() and (pan > SIDE_DEG).any()),
        "reached": bool(len(reach)),
        "decide_frame": int(cross[0]) if len(cross) else None,
        "commit_frame": int(commit[0]) if len(commit) else None,
        "reach_frame": int(reach[0]) if len(reach) else None,
        "peak_pan": round(float(pan[i]), 1),
        "max_lift": round(float(lift.max()), 1),
    }


def states(path):
    return np.array(pd.read_parquet(path, columns=["observation.state"])["observation.state"].tolist(), dtype=float)


def frame_at(video: Path, idx: int) -> np.ndarray:
    with av.open(str(video)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i == idx:
                return f.to_ndarray(format="rgb24")
    return None


def save_jpg(img, name, width=480, q=78):
    im = Image.fromarray(img)
    im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im.save(FIGS / name, quality=q)


# ---------- schedule -> round of each rollout ----------
sched = list(csv.DictReader(open(HERE / "eval_schedule.csv")))
round_bounds = defaultdict(list)  # (model, split) -> [(round, start, end)]
cum = defaultdict(int)
for r in sched:
    key = (r["model"], r["split"])
    a = cum[key]
    cum[key] += int(r["episodes"])
    round_bounds[key].append((int(r["round"]), a, cum[key], int(r["block"])))


def round_of(key, e):
    for rnd, a, b, blk in round_bounds[key]:
        if a <= e < b:
            return rnd, blk
    return None, None


# ---------- cup checks ----------
last_check = {}
for l in open(HERE / "block_checks.jsonl"):
    d = json.loads(l)
    last_check[d["dataset"]] = d
watch = {}
for l in open(HERE / "cup_watch.jsonl"):
    d = json.loads(l)
    watch[(d["dataset"], d["episode"])] = d  # last entry wins (a crashed rollout's index is reused)

# ---------- rollouts ----------
rollouts, traj = [], {}
for model, split in MODELS:
    name = f"eval_{model}_{split}"
    ds = ROOT / name
    log = [json.loads(l) for l in open(ds / "meta/rollout_log.jsonl")]
    eps = {d["episode_index"]: d for d in log if d["type"] == "episode" and d.get("saved")}
    cc = last_check.get(name, {}).get("cups_at_start", {})
    pans = []
    for p in sorted((ds / "data").glob("chunk-*/episode_*.parquet")):
        e = int(p.stem.split("_")[1])
        st = states(p)
        s = score(st)
        lg = eps.get(e, {})
        steps = lg.get("step_s", [])
        plans = [x for x in steps if x > 0.2]
        first_chunk = np.array(lg["chunks"][0]["actions"]) if lg.get("chunks") else None
        fc_side = None
        if first_chunk is not None:
            dd = first_chunk[:, 0] - st[0, 0]
            j = np.abs(dd).argmax()
            fc_side = "L" if dd[j] < -SIDE_DEG else "R" if dd[j] > SIDE_DEG else "neither"
        # In which planned chunk did the plan first leave the +-15 deg band? (side decided at that replan)
        decided_chunk_step = None
        for ch in lg.get("chunks", []):
            a = np.array(ch["actions"])[:, 0] - st[0, 0]
            if (np.abs(a) > SIDE_DEG).any():
                decided_chunk_step = ch["step"]
                break
        rnd, blk = round_of((model, split), e)
        cs = cc.get(str(e), {})
        cw = watch.get((name, e), {}).get("cups", {})
        img0 = frame_at(ds / f"videos/chunk-000/observation.images.fixed/episode_{e:06d}.mp4", 0)
        rollouts.append({
            "model": model, "split": split, "episode": e, "round": rnd, "block": blk,
            "wall_start": lg.get("wall_start"),
            **s,
            "first_chunk_side": fc_side, "decided_chunk_step": decided_chunk_step,
            "n_chunks": len(lg.get("chunks", [])),
            "start_obs": [round(x, 2) for x in lg.get("start_pose_observed", [])],
            "duration_s": round(lg["step_t"][-1], 2) if lg.get("step_t") else None,
            "plan_s_mean": round(float(np.mean(plans)), 3) if plans else None,
            "plan_s_first": round(plans[0], 3) if plans else None,
            "cup_video": {k: cs.get(k, {}).get("shift_px") for k in ("left cup", "right cup")},
            "cup_video_match": {k: cs.get(k, {}).get("match") for k in ("left cup", "right cup")},
            "cup_live": {k: cw.get(k, {}).get("shift_px") for k in ("left cup", "right cup")},
            "cup_live_match": {k: cw.get(k, {}).get("match") for k in ("left cup", "right cup")},
            "brightness0": round(float(img0.mean()), 2) if img0 is not None else None,
        })
        pans.append([round(float(x), 1) for x in st[:MAX_FRAMES, 0] - st[0, 0]])
    traj[f"{model}_{split}"] = pans
    print(name, len(pans))

R = pd.DataFrame(rollouts)


# Alternative scoring rules (robustness): where the arm dwells (median pan over moves 40-100, i.e. after the
# reach and before the 100-move ACT replan) and where it ends (move 119).
def side_of(x):
    return "L" if x < -SIDE_DEG else "R" if x > SIDE_DEG else "neither"


for key in traj:
    m, s = key.split("_", 1)
    T = np.array(traj[key])
    idx = R.index[(R.model == m) & (R.split == s)]
    R.loc[idx, "dwell_pan"] = np.median(T[:, 40:100], 1).round(1)
    R.loc[idx, "final_pan"] = T[:, -1]
R["dwell_choice"] = R.dwell_pan.apply(side_of)
R["final_choice"] = R.final_pan.apply(side_of)


# First planned chunk: where the very first plan points the base joint after 8 moves (the part DP executes)
def lean8(r):
    lg = [json.loads(l) for l in open(ROOT / f"eval_{r.model}_{r.split}/meta/rollout_log.jsonl")]
    d = next(x for x in lg if x["type"] == "episode" and x.get("saved") and x["episode_index"] == r.episode)
    a = np.array(d["chunks"][0]["actions"])[:, 0] - d["start_pose_observed"][0]
    return round(float(a[min(7, len(a) - 1)]), 2)


R["first_plan_lean8"] = R.apply(lean8, axis=1)


# Camera colour (red/blue ratio of the first frame): the overhead camera came back orange after a replug
def rb(r, cam):
    v = ROOT / f"eval_{r.model}_{r.split}/videos/chunk-000/observation.images.{cam}/episode_{r.episode:06d}.mp4"
    m = frame_at(v, 0).reshape(-1, 3).astype(float).mean(0)
    return round(m[0] / m[2], 3)


R["fixed_rb"] = R.apply(lambda r: rb(r, "fixed"), axis=1)
R["handeye_rb"] = R.apply(lambda r: rb(r, "handeye"), axis=1)
R["colour_cast"] = R.fixed_rb > 1.3


def flagged(r):
    v, w = r["cup_video"], r["cup_live"]
    vm, wm = r["cup_video_match"], r["cup_live_match"]
    bad = False
    for k in ("left cup", "right cup"):
        if (v.get(k) or 0) > 20 or (w.get(k) or 0) > 20 or (vm.get(k) or 1) < 0.86 or (wm.get(k) or 1) < 0.86:
            bad = True
    return bad


R["cup_flag"] = R.apply(flagged, axis=1)
R["cup_flag_both"] = R.apply(lambda r: any(
    ((r["cup_video"].get(k) or 0) > 20 or (r["cup_video_match"].get(k) or 1) < 0.86) and
    ((r["cup_live"].get(k) or 0) > 20 or (r["cup_live_match"].get(k) or 1) < 0.86) for k in ("left cup", "right cup")), axis=1)

# ---------- demos ----------
labels = {int(r["episode_index"]): r["actual"] for r in csv.DictReader(open(HERE / "labels.csv"))}
splits = json.load(open(HERE / "splits_balanced.json"))
demos, demo_traj = [], []
for e in range(151):
    p = ROOT / f"cups_pool/data/chunk-000/episode_{e:06d}.parquet"
    st = states(p)
    pan = st[:, 0]
    move = np.where(np.abs(pan - pan[0]) > 3)[0]
    onset = int(move[0]) if len(move) else 0
    d = pan - pan[0]
    i = int(np.abs(d).argmax())
    cross = np.where(np.abs(d) > SIDE_DEG)[0]
    demos.append({"episode": e, "label": labels.get(e), "frames": len(st), "onset": onset,
                  "decide_after_onset": int(cross[0]) - onset if len(cross) else None,
                  "peak_pan": round(float(pan[i]), 1), "start_pan": round(float(pan[0]), 1),
                  "in_split": [k for k, v in splits.items() if e in v]})
    seg = pan[onset: onset + MAX_FRAMES] - pan[onset]
    demo_traj.append([round(float(x), 1) for x in seg])
D = pd.DataFrame(demos)

# ---------- summary per model ----------
summary = []
for model, split in MODELS:
    g = R[(R.model == model) & (R.split == split)]
    n = len(g)
    left, right = int((g.choice == "L").sum()), int((g.choice == "R").sum())
    lo, hi = wilson(right, left + right)
    t = TRAINED_RIGHT[split]
    pr = right / (left + right)
    # entropy of the choice vs the training ratio
    def H(p):
        return 0.0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    def lr(gg, col="choice"):
        l_, r_ = int((gg[col] == "L").sum()), int((gg[col] == "R").sum())
        return {"left": l_, "right": r_, "neither": len(gg) - l_ - r_,
                "robot_right": round(r_ / (l_ + r_), 3) if l_ + r_ else None,
                "ci": [round(x, 3) for x in wilson(r_, l_ + r_)]}

    sens = {
        "dwell rule": lr(g, "dwell_choice"), "final-position rule": lr(g, "final_choice"),
        "without cup flags (both checks)": lr(g[~g.cup_flag_both]),
        "without cup flags (either check)": lr(g[~g.cup_flag]),
        "without orange-cast rollouts": lr(g[~g.colour_cast]),
    }
    clean = g[~g.cup_flag_both]
    cl, cr = int((clean.choice == "L").sum()), int((clean.choice == "R").sum())
    by_round = {int(r): {"L": int((gg.choice == "L").sum()), "R": int((gg.choice == "R").sum()),
                         "neither": int((gg.choice == "neither").sum())} for r, gg in g.groupby("round")}
    # chi-square homogeneity across rounds (L vs R)
    rows = [(v["L"], v["R"]) for v in by_round.values() if v["L"] + v["R"] > 0]
    chi = None
    if len(rows) > 1:
        tot = sum(a + b for a, b in rows)
        cL, cR = sum(a for a, _ in rows), sum(b for _, b in rows)
        if cL and cR:
            x2 = sum((o - e) ** 2 / e for a, b in rows for o, e in
                     ((a, (a + b) * cL / tot), (b, (a + b) * cR / tot)))
            chi = {"chi2": round(x2, 2), "dof": len(rows) - 1, "p": round(chi2_sf(x2, len(rows) - 1), 3)}
    seq = [1 if c == "R" else 0 if c == "L" else None for c in g.sort_values("episode").choice]
    summary.append({
        "model": model, "split": split, "planned": {"act": 50, "dp": 50}[model] * (2 if split == "95_5" else 1),
        "rollouts": n, "left": left, "right": right, "neither": n - left - right,
        "switched": int(g.switched.sum()), "no_reach": int((~g.reached).sum()),
        "trained_right": t, "robot_right": round(pr, 3), "ci": [round(lo, 3), round(hi, 3)],
        "abs_error": round(abs(pr - t), 3),
        "binom_p": binom_test(right, left + right, t),
        "entropy_bits": round(H(pr), 3), "trained_entropy_bits": round(H(t), 3),
        "clean_only": {"left": cl, "right": cr, "robot_right": round(cr / (cl + cr), 3) if cl + cr else None,
                       "ci": [round(x, 3) for x in wilson(cr, cl + cr)]},
        "sensitivity": sens, "colour_cast": int(g.colour_cast.sum()),
        "first_plan_lean_vs_choice": {f"{a}->{b}": int(((np.sign(g.first_plan_lean8) > 0) == (a == "R")).mul(g.choice == b).sum())
                                      for a in ("L", "R") for b in ("L", "R", "neither")},
        "cup_flagged": int(g.cup_flag.sum()), "cup_flagged_both": int(g.cup_flag_both.sum()),
        "by_round": by_round, "round_homogeneity": chi,
        "runs_test": runs_test(seq),
        "decide_frame_median": float(np.nanmedian(g.decide_frame.astype(float))),
        "decide_frame_iqr": [float(np.nanpercentile(g.decide_frame.astype(float), q)) for q in (25, 75)],
        "commit_frame_median": float(np.nanmedian(g.commit_frame.astype(float))),
        "first_chunk_agrees": int((g.first_chunk_side == g.choice).sum()),
        "duration_median": float(g.duration_s.median()), "plan_s_median": float(g.plan_s_mean.median()),
        "start_spread": np.ptp(np.array(g.start_obs.tolist())[:, :4], 0).round(2).tolist(),
    })
    print(model, split, left, right, n - left - right)

# Between-split comparisons within a method (Fisher, L vs R)
pairs = {}
for model in ("act", "dp"):
    for a, b in (("50_50", "80_20"), ("80_20", "95_5"), ("50_50", "95_5")):
        sa = next(s for s in summary if s["model"] == model and s["split"] == a)
        sb = next(s for s in summary if s["model"] == model and s["split"] == b)
        pairs[f"{model} {a} vs {b}"] = fisher(sa["right"], sa["left"], sb["right"], sb["left"])
# ACT vs DP at each split
for split in TRAINED_RIGHT:
    sa = next(s for s in summary if s["model"] == "act" and s["split"] == split)
    sb = next(s for s in summary if s["model"] == "dp" and s["split"] == split)
    pairs[f"act vs dp {split}"] = fisher(sa["right"], sa["left"], sb["right"], sb["left"])

# Spearman-style monotonicity: does the right-rate fall as the right share in training falls?
# Report the simple ordering per method.
mono = {m: [next(s["robot_right"] for s in summary if s["model"] == m and s["split"] == sp) for sp in TRAINED_RIGHT]
        for m in ("act", "dp")}

# ---------- what predicts the side? (rollouts that chose L or R) ----------
predictors = {}
for model, split in MODELS:
    g = R[(R.model == model) & (R.split == split) & R.choice.isin(["L", "R"])]
    y = (g.choice == "R").astype(int).tolist()
    if 0 < sum(y) < len(y):
        so = np.array(g.start_obs.tolist())
        feats = {
            "start pan": so[:, 0], "start lift": so[:, 1], "start elbow": so[:, 2], "start wrist flex": so[:, 3],
            "start wrist roll": so[:, 4], "start gripper": so[:, 5],
            "right-cup offset (video)": np.array([c.get("right cup") or np.nan for c in g.cup_video]),
            "left-cup offset (video)": np.array([c.get("left cup") or np.nan for c in g.cup_video]),
            "scene brightness": g.brightness0.to_numpy(float),
            "rollout order": g.episode.to_numpy(float),
        }
        out = {}
        for k, x in feats.items():
            ok = ~np.isnan(x)
            xx, yy = x[ok].tolist(), [v for v, o in zip(y, ok) if o]
            a = auc(xx, yy)
            out[k] = {"auc": round(a, 3) if a is not None else None, "p": round(perm_p_auc(xx, yy, 2000), 4),
                      "mean_R": round(float(np.mean([v for v, t in zip(xx, yy) if t])), 2),
                      "mean_L": round(float(np.mean([v for v, t in zip(xx, yy) if not t])), 2)}
        predictors[f"{model}_{split}"] = out
# Holm correction across every predictor test
tests = sorted(((v["p"], m, k) for m, d in predictors.items() for k, v in d.items() if v["p"] is not None))
M, running = len(tests), 0.0
for i, (p, m, k) in enumerate(tests):
    running = max(running, min(1.0, (M - i) * p))
    predictors[m][k]["p_holm"] = round(running, 4)
predictor_tests = M

# Pilot runs (before the main test; kept for the sensitivity story)
pilots = []
for d in sorted(ROOT.glob("eval_pilot_*")):
    ch = [score(states(p))["choice"] for p in sorted((d / "data").glob("chunk-*/episode_*.parquet"))]
    pilots.append({"name": d.name, "choices": "".join({"L": "L", "R": "R", "neither": "-"}[c] for c in ch)})

# ---------- images ----------
def first_with(model, split, side):
    g = R[(R.model == model) & (R.split == split) & (R.choice == side) & ~R.cup_flag]
    return g.iloc[0] if len(g) else None


figs = {}
r0 = R[(R.model == "act") & (R.split == "80_20")].iloc[0]
v = ROOT / f"eval_act_80_20/videos/chunk-000/observation.images.fixed/episode_{r0.episode:06d}.mp4"
save_jpg(frame_at(v, 0), "scene_overhead.jpg", 560)
v = ROOT / f"eval_act_80_20/videos/chunk-000/observation.images.handeye/episode_{r0.episode:06d}.mp4"
save_jpg(frame_at(v, 0), "scene_handeye.jpg", 560)
for side in ("L", "R"):
    r = first_with("dp", "50_50", side)
    for cam in ("fixed", "handeye"):
        v = ROOT / f"eval_dp_50_50/videos/chunk-000/observation.images.{cam}/episode_{r.episode:06d}.mp4"
        frames = [0, 20, 40, 60, 80, 119]
        for k, fi in enumerate(frames):
            save_jpg(frame_at(v, fi), f"strip_{side}_{cam}_{k}.jpg", 240, 72)
    figs[side] = {"model": "dp_50_50", "episode": int(r.episode), "frames": frames}
# The demo the cup positions were referenced against
v = ROOT / "cups_pool/videos/chunk-000/observation.images.fixed/episode_000140.mp4"
save_jpg(frame_at(v, 0), "demo_overhead.jpg", 560)
# A cup-flag example (largest video offset)
R["max_off"] = R.cup_video.apply(lambda c: max((c.get("left cup") or 0), (c.get("right cup") or 0)))
worst = R.sort_values("max_off").iloc[-1]
v = ROOT / f"eval_{worst.model}_{worst.split}/videos/chunk-000/observation.images.fixed/episode_{worst.episode:06d}.mp4"
save_jpg(frame_at(v, 0), "cup_flag_worst.jpg", 560)
for name, ds_, e in (("cup_hand.jpg", "eval_dp_80_20", 33), ("orange_cast.jpg", "eval_dp_50_50", 40)):
    save_jpg(frame_at(ROOT / f"{ds_}/videos/chunk-000/observation.images.fixed/episode_{e:06d}.mp4", 0), name, 400)
figs["cup_worst"] = {"model": f"{worst.model}_{worst.split}", "episode": int(worst.episode), "offset": worst.max_off}

# ---------- timing ----------
checks = [json.loads(l) for l in open(HERE / "block_checks.jsonl")]
starts = pd.to_datetime(R.wall_start)
timing = {
    "first_rollout": str(starts.min()), "last_rollout": str(starts.max()),
    "hours_span": round((starts.max() - starts.min()).total_seconds() / 3600, 2),
}

json.dump({
    "summary": summary, "pairs": pairs, "monotone": mono, "predictors": predictors, "predictor_tests": predictor_tests,
    "pilots": pilots, "timing": timing, "figs": figs,
    "rollouts": json.loads(R.drop(columns=["max_off"]).to_json(orient="records")),
    "traj": traj, "demos": json.loads(D.to_json(orient="records")), "demo_traj": demo_traj,
    "check_models_v2": json.load(open(HERE / "check_models_v2.json")),
}, open(OUT / "analysis.json", "w"))
print("wrote", OUT / "analysis.json")
