"""Label every recorded demo by where the arm actually went, then build the splits.

The side comes from the base joint (shoulder_pan): the arm swings about -27 deg for
the robot's left cup and +28 deg for the right cup. A demo whose base never moves
more than 15 deg from its start gets no label and is left out of every split
(episode 41 was one of these).

Every split has 100 demos and only the left/right ratio changes.

splits_balanced.json (use this): each split takes its left demos evenly spaced through
all the left demos in recording order, and its right demos evenly spaced through all the
right demos. So both sides come from every recording session in the same proportions, and
the scene's slow drift between sessions (light, cup and camera shifts) carries no
information about which side a demo went to.

splits_actual.json (kept for the record, do NOT train on it): the first N left and first
N right demos in recording order. That made session predict side (e.g. in 50_50 every demo
after episode 73 was a right reach), and the first models trained on it learned to read
the session from the scene instead of learning the left/right ratio.

Usage: python build_splits.py <dataset_root>
  -> writes labels.csv, splits_balanced.json and splits_actual.json here.
"""

import csv
import json
import sys
from pathlib import Path

import pandas as pd

SPLITS = {"50_50": (50, 50), "80_20": (80, 20), "95_5": (95, 5)}
MIN_SWING_DEG = 15

root = Path(sys.argv[1])
out = Path(__file__).parent
schedule = {int(r["episode_index"]): r["side"] for r in csv.DictReader(open(out / "schedule.csv"))}

labels = {}
for f in sorted((root / "data").glob("chunk-*/episode_*.parquet")):
    ep = int(f.stem.split("_")[1])
    pan = pd.Series([s[0] for s in pd.read_parquet(f, columns=["observation.state"])["observation.state"]])
    swing = (pan - pan.iloc[0])[(pan - pan.iloc[0]).abs().idxmax()]
    labels[ep] = "L" if swing < -MIN_SWING_DEG else "R" if swing > MIN_SWING_DEG else "-"

with open(out / "labels.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["episode_index", "scheduled", "actual"])
    w.writerows((ep, schedule.get(ep, ""), side) for ep, side in sorted(labels.items()))

left = [ep for ep, s in sorted(labels.items()) if s == "L"]
right = [ep for ep, s in sorted(labels.items()) if s == "R"]
skipped = [ep for ep, s in labels.items() if s == "-"]
mismatched = [ep for ep, s in labels.items() if s != "-" and s != schedule.get(ep)]
print(f"{len(labels)} demos: {len(left)} left, {len(right)} right, skipped {skipped}, off-schedule {mismatched}")

def evenly_spaced(eps: list[int], n: int) -> list[int]:
    """n items spread evenly from first to last through eps (which is in recording order)."""
    if n == 1:
        return [eps[len(eps) // 2]]
    return [eps[round(i * (len(eps) - 1) / (n - 1))] for i in range(n)]


first_n, balanced = {}, {}
for name, (nl, nr) in SPLITS.items():
    if len(left) < nl or len(right) < nr:
        sys.exit(f"Not enough demos for {name}: need {nl}L/{nr}R, have {len(left)}L/{len(right)}R")
    first_n[name] = sorted(left[:nl] + right[:nr])
    balanced[name] = sorted(evenly_spaced(left, nl) + evenly_spaced(right, nr))
(out / "splits_actual.json").write_text(json.dumps(first_n))
(out / "splits_balanced.json").write_text(json.dumps(balanced))

# Balance check: within each stretch of 30 recorded episodes, the share of right demos
# should sit near the split's overall share. In the old first-N splits it swings to 0 or 100%.
last = max(labels)
bins = [(b, min(b + 29, last)) for b in range(0, last + 1, 30)]
for title, splits in [("BALANCED (use)", balanced), ("first-N (old)", first_n)]:
    print(f"\n{title}: right share per block of 30 recorded episodes")
    for name, eps in splits.items():
        cells = []
        for lo, hi in bins:
            inside = [e for e in eps if lo <= e <= hi]
            r = sum(labels[e] == "R" for e in inside)
            cells.append(f"{lo:3d}-{hi:<3d} {r:2d}/{len(inside):<2d}")
        print(f"  {name:6s} " + " | ".join(cells))
