"""Offline checks on a folder of trained models, before spending robot time on them.

Usage: python check_models.py models_v2  [--quick] [--splits splits_balanced.json]
  -> prints a pass/fail report and writes check_<folder>.json here (numbers for the report).

Checks:
 1. Files: every <model>_<split> folder loads on the CPU and was trained on exactly the
    episodes in splits_balanced.json; steps/batch/seed match across a method's splits.
 2. Speed: seconds per planning call on this laptop (ACT; Diffusion with DDIM 10 steps).
 3. Reaching (Diffusion): from a demo frame just after the arm started moving, the planned
    base swing continues to the side that demo went. Shows the model learned the task.
 4. Side leak (ACT): 3 s before the arm moves in a demo, ask the model for its plan and
    see whether the planned side matches where that demo went. Nothing visible changes
    in that window, so a clean model can't do better than chance. Done separately for
    demos the model trained on and demos it never saw. This is the test that caught the
    session confound in the first models (50_50: 41/50 unseen late LEFT demos -> "right").
    Diffusion plans only 0.8 s ahead, so from a still frame its plan is just "wait";
    this test needs ACT's 5 s plans.
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_flush_denormal(True)  # same as record.py: trained weights hold many denormal floats

import lerobot.policies  # noqa: F401  (registers policy types)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

HERE = Path(__file__).parent
KEYS = ["observation.state", "observation.images.fixed", "observation.images.handeye"]
SIDE_DEG = 10  # planned base swing beyond this counts as choosing a side
LEAD_FRAMES = 60  # 3 s at 20 Hz before the arm starts to move
# Side dependence on unseen demos: how much more often the plan picks a side when the demo
# really went that way (0 = plan ignores the true side, +1 = always matches, -1 = always the
# opposite). A clean model sits near 0; the confounded 50_50 model scored -0.82 (see report).
LEAK_LIMIT = 0.30
REACH_OFFSET = 12  # frames after motion onset for the Diffusion reach check

folder = HERE / sys.argv[1]
quick = "--quick" in sys.argv
labels = {int(r["episode_index"]): r["actual"] for r in csv.DictReader(open(HERE / "labels.csv"))}
SPLITS_FILE = sys.argv[sys.argv.index("--splits") + 1] if "--splits" in sys.argv else "splits_balanced.json"
splits = json.load(open(HERE / SPLITS_FILE))
usable = sorted(e for e, s in labels.items() if s in "LR")
pool = LeRobotDataset("YOUR_HF_USER/cups_pool", episodes=usable, video_backend="pyav")
pos = {e: j for j, e in enumerate(usable)}
report, problems = {}, []


def frame(e: int, offset: int | str) -> dict:
    """Observation from demo e at `offset` frames before motion ("lead") or after it ("go")."""
    a, b = int(pool.episode_data_index["from"][pos[e]]), int(pool.episode_data_index["to"][pos[e]])
    st = torch.stack(pool.hf_dataset.select(range(a, b))["observation.state"]).numpy()
    onset = int(np.argmax(np.abs(st[:, :3] - st[0, :3]).max(1) > 2))
    i = max(onset - LEAD_FRAMES, 5) if offset == "lead" else min(onset + offset, b - a - 1)
    return {k: pool[a + i][k] for k in KEYS}


def planned_side(policy, obs: dict) -> str:
    policy.reset()
    with torch.no_grad():
        pan = policy.predict_action_chunk({k: v.unsqueeze(0) for k, v in obs.items()})[0][:, 0].numpy()
    swing = pan[np.abs(pan - pan[0]).argmax()] - obs["observation.state"][0].item()
    return "L" if swing < -SIDE_DEG else "R" if swing > SIDE_DEG else "-"


def side_dependence(pairs: list[tuple[str, str]]) -> float:
    """Average over sides of P(plan = side | demo went side) - P(plan = side | demo went other way)."""
    def rate(pred, true):
        hits = [p == pred for t, p in pairs if t == true]
        return np.mean(hits) if hits else np.nan
    return float(np.nanmean([rate("R", "R") - rate("R", "L"), rate("L", "L") - rate("L", "R")]))


# 1. Files and settings
loaded = {}
settings = {}
for d in sorted(p for p in folder.iterdir() if p.is_dir()):
    model, split = d.name.split("_", 1)
    try:
        tc = json.load(open(d / "train_config.json"))
        cls = ACTPolicy if model == "act" else DiffusionPolicy
        overrides = [] if model == "act" else ["--noise_scheduler_type=DDIM", "--num_inference_steps=10"]
        cfg = PreTrainedConfig.from_pretrained(d, cli_overrides=overrides)
        cfg.device = "cpu"
        loaded[d.name] = (model, split, cls.from_pretrained(d, config=cfg).eval())
    except Exception as e:
        problems.append(f"{d.name}: does not load ({e})")
        continue
    if sorted(tc["dataset"]["episodes"]) != sorted(splits[split]):
        problems.append(f"{d.name}: trained on different episodes than {SPLITS_FILE}[{split}]")
    settings.setdefault(model, {})[split] = (tc["steps"], tc["batch_size"], tc["seed"])
for model, per in settings.items():
    if len(set(per.values())) > 1:
        problems.append(f"{model}: steps/batch/seed differ across splits {per}")
print(f"1. Files: {len(loaded)} models loaded; settings {settings}")
expected = {f"{m}_{s}" for m in ("act", "dp") for s in splits}
if set(loaded) != expected:
    problems.append(f"missing models: {sorted(expected - set(loaded))}")

# 2. Speed
probe = frame(usable[0], "lead")
for name, (model, split, pol) in loaded.items():
    times = []
    for _ in range(3):
        pol.reset()
        t = time.perf_counter()
        with torch.no_grad():
            pol.select_action({k: v.unsqueeze(0) for k, v in probe.items()})
        times.append(time.perf_counter() - t)
    report.setdefault(name, {})["plan_seconds"] = round(min(times), 2)
print("2. Seconds per planning call:", {n: r["plan_seconds"] for n, r in report.items()})

# 3. Reaching (Diffusion): continue an already-started swing in the right direction
step = 4 if quick else 2
for name, (model, split, pol) in loaded.items():
    if model != "dp":
        continue
    eps = [e for e in usable if labels[e] in "LR"][::step][:30]
    pairs = []
    for e in eps:
        obs = frame(e, REACH_OFFSET)
        pol.reset()
        with torch.no_grad():  # select_action fills Diffusion's observation queue, then plans 8 moves
            first = pol.select_action({k: v.unsqueeze(0) for k, v in obs.items()})
        chunk = torch.stack([first, *pol._queues["action"]])[:, 0, 0].numpy()
        d = chunk[-1] - obs["observation.state"][0].item()
        pairs.append((labels[e], "L" if d < 0 else "R"))
    acc = np.mean([t == p for t, p in pairs])
    report[name]["reach_direction_correct"] = round(float(acc), 2)
    if acc < 0.7:
        problems.append(f"{name}: planned swing continues the demo's direction only {acc:.0%} of the time")
print("3. Diffusion continues a started reach the right way:",
      {n: r.get("reach_direction_correct") for n, r in report.items() if n.startswith("dp")})

# 4. Side leak (ACT)
for name, (model, split, pol) in loaded.items():
    if model != "act":
        continue
    trained = set(splits[split])
    groups = {"unseen": [e for e in usable if e not in trained], "trained": sorted(trained)}
    for g, eps in groups.items():
        eps = eps[::step] if quick and g == "trained" else eps
        pairs = [(labels[e], planned_side(pol, frame(e, "lead"))) for e in eps]
        counts = {s: {p: sum(1 for t, q in pairs if t == s and q == p) for p in "LR-"} for s in "LR"}
        dep = side_dependence(pairs)
        report[name][f"leak_{g}"] = {"side_dependence": round(dep, 2), "plans_by_true_side": counts}
        print(f"4. {name} {g:7s} demos, plan 3 s before motion: side dependence {dep:+.2f}  "
              f"(L demos -> {counts['L']}, R demos -> {counts['R']})")
    dep = report[name]["leak_unseen"]["side_dependence"]
    if np.isnan(dep):
        # 50_50 uses every right demo, so its unseen demos are all left and there is nothing to
        # compare. (A clean ACT may answer the same side for every still frame, so a one-sided
        # result alone proves nothing.) The balanced split itself is the guarantee here.
        print(f"   {name}: unseen demos are all one side, so side dependence can't be measured")
    elif abs(dep) > LEAK_LIMIT:
        problems.append(f"{name}: its plan depends on which side unseen demos went before they move "
                        f"({dep:+.2f}; + = reads the side, - = reads the session)")

out = HERE / f"check_{folder.name}.json"
out.write_text(json.dumps({"problems": problems, "models": report}, indent=1))
print("\nRESULT:", "PASS" if not problems else "PROBLEMS")
for p in problems:
    print("  -", p)
print(f"Details saved to {out}")
