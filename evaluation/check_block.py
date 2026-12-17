"""Check one finished test block before starting the next.

Usage: python check_block.py <model> <split> <expected_total> [--pilot]
  e.g. python check_block.py dp 80_20 17      (eval_dp_80_20 should now hold 17 rollouts)

Prints PASS or STOP with reasons, and appends the numbers to experiment\block_checks.jsonl
(one line per check, for the report). Exit code 0 = PASS, 1 = STOP.

Checks:
 - rollout count matches what the schedule says should exist by now
 - every saved rollout: exactly 120 moves, both camera videos present and complete
 - run settings unchanged (moves, fps, reset, start pose, Diffusion DDIM 10 steps)
 - every rollout started from the same pose (the robot reached the ready pose)
 - both cups were on their marks at the start of every rollout (overhead camera vs the demos)
 - the block's console log has no crash
"""

import csv
import json
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = Path.home() / ".cache/huggingface/lerobot/YOUR_HF_USER"
MOVES = 120
START = {"pan": (-0.6, 2.5), "lift": (-85.3, 2.5), "elbow": (74.9, 2.5), "wrist_flex": (23.8, 2.5)}
READY = [-0.4, -85.1, 71.0, 22.4, -0.5, 0.9]
# Cup boxes in the overhead image (640x480, after rotation), centred on each cup in the demos.
CUPS = {"left cup": (10, 170, 180, 330), "right cup": (400, 70, 580, 250)}  # x0, y0, x1, y1
CUP_SHIFT_PX = 20  # placed cups measured 2-16 px (taped right cup ~9-14); knocked/misplaced 22-39 px -> STOP
CUP_MATCH = 0.86  # placed cups 0.90-0.94; a fallen or moved cup 0.61-0.83 -> STOP

model, split, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
pilot = "--pilot" in sys.argv
name = f"eval_{'pilot_' if pilot else ''}{model}_{split}"
ds = ROOT / name
problems, notes = [], []


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def first_frame(path: Path) -> np.ndarray:
    with av.open(str(path)) as c:
        return next(c.decode(video=0)).to_ndarray(format="rgb24")


def frame_count(path: Path) -> int:
    with av.open(str(path)) as c:
        return sum(1 for _ in c.decode(video=0))


# Reference: median first overhead frame of the last demo session (arm at home; it doesn't cover the cups)
ref = np.median(np.stack([first_frame(ROOT / f"cups_pool/videos/chunk-000/observation.images.fixed/episode_{e:06d}.mp4")
                          for e in (120, 125, 130, 135, 140, 145, 150)]), 0).astype(np.uint8)


def cup_check(img: np.ndarray) -> dict:
    out = {}
    for cup, (x0, y0, x1, y1) in CUPS.items():
        a, b = gray(ref[y0:y1, x0:x1]), gray(img[y0:y1, x0:x1])
        win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
        an, bn = (a - a.mean()) / (a.std() + 1e-6), (b - b.mean()) / (b.std() + 1e-6)
        out[cup] = {"shift_px": round(float(np.hypot(dx, dy)), 1), "match": round(float((an * bn).mean()), 2)}
    return out


if not (ds / "meta/info.json").exists():
    print(f"STOP: {name} has no dataset yet")
    sys.exit(1)

total = json.load(open(ds / "meta/info.json"))["total_episodes"]
if total != expected:
    problems.append(f"{name} holds {total} rollouts, schedule says {expected}")

# Rollout log: settings and start poses
log = [json.loads(l) for l in open(ds / "meta/rollout_log.jsonl")]
sessions = [d for d in log if d["type"] == "session"]
saved = [d for d in log if d["type"] == "episode" and d.get("saved")]
for s in sessions:
    want = {"max_steps": MOVES, "fps": 20, "reset_time_s": 2, "start_pose": READY}
    if model == "dp":
        want |= {"noise_scheduler_type": "DDIM", "num_inference_steps": 10}
    for k, v in want.items():
        if s.get(k) != v:
            problems.append(f"session {s['time']}: {k} = {s.get(k)}, expected {v}")
    if not Path(s["policy_path"]).name == f"{model}_{split}":
        problems.append(f"session {s['time']}: wrong model {s['policy_path']}")
start_dev = []
for d in saved:
    obs = d["start_pose_observed"]
    for j, (k, (centre, tol)) in enumerate(START.items()):
        if abs(obs[j] - centre) > tol:
            problems.append(f"rollout {d['episode_index']}: start {k} {obs[j]:.1f} (expected {centre}+/-{tol})")
    start_dev.append(obs[:4])
    if len(d["step_t"]) != MOVES:
        problems.append(f"rollout {d['episode_index']}: {len(d['step_t'])} moves logged")

# Data and videos
df = pd.concat(pd.read_parquet(f, columns=["episode_index"]) for f in sorted((ds / "data").rglob("*.parquet")))
counts = df.episode_index.value_counts().sort_index()
for e, n in counts.items():
    if n != MOVES:
        problems.append(f"rollout {e}: {n} frames saved, expected {MOVES}")
cups = {}
for e in counts.index:
    for cam in ("fixed", "handeye"):
        v = ds / f"videos/chunk-000/observation.images.{cam}/episode_{e:06d}.mp4"
        if not v.exists():
            problems.append(f"rollout {e}: {cam} video missing")
        elif frame_count(v) != counts[e]:
            problems.append(f"rollout {e}: {cam} video has {frame_count(v)} frames, data has {counts[e]}")
    v = ds / f"videos/chunk-000/observation.images.fixed/episode_{e:06d}.mp4"
    if v.exists():
        cups[int(e)] = cup_check(first_frame(v))
        for cup, r in cups[int(e)].items():
            if r["shift_px"] > CUP_SHIFT_PX or r["match"] < CUP_MATCH:
                problems.append(f"rollout {e}: {cup} off its mark at the start (shift {r['shift_px']} px, match {r['match']})")

# Console log of the most recent block for this dataset
logs = sorted((HERE / "logs").glob(f"{name}_*.log"), key=lambda p: p.stat().st_mtime)
if logs:
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    if "Traceback" in text:
        problems.append(f"crash in {logs[-1].name}")
    if "Batch video encoding completed" not in text and "Encoding videos" in text:
        problems.append(f"video encoding did not finish in {logs[-1].name}")

# Timing (for the report)
dur = [d["step_t"][-1] for d in saved if d["step_t"]]
plans = [s for d in saved for s in d.get("step_s", []) if s > 0.2]
summary = {
    "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": name, "expected": expected, "total": total,
    "rollout_seconds_median": round(float(np.median(dur)), 1) if dur else None,
    "plan_seconds_median": round(float(np.median(plans)), 2) if plans else None,
    "start_pose_spread_deg": np.ptp(np.array(start_dev), 0).round(1).tolist() if start_dev else None,
    "cups_at_start": cups, "problems": problems,
}
with open(HERE / "block_checks.jsonl", "a") as f:
    f.write(json.dumps(summary) + "\n")

print(f"{name}: {total} rollouts (expected {expected}); rollout {summary['rollout_seconds_median']} s; "
      f"plan {summary['plan_seconds_median']} s; start spread {summary['start_pose_spread_deg']}")
worst = {cup: max(c[cup]["shift_px"] for c in cups.values()) for cup in CUPS} if cups else {}
print(f"largest cup offset at a rollout start: {worst} px")
if problems:
    print("STOP:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("PASS")



