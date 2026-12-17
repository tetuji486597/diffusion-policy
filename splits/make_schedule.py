"""Generate the demo recording order and the per-split episode lists.

Record one pool of demos (100 left + 50 right) in a shuffled order, then build
every split by picking episodes from that pool, so each training set has
exactly 100 demos and only the left/right ratio changes.

Usage: python make_schedule.py  -> writes schedule.csv and splits.json here.
"""

import csv
import json
import random
from pathlib import Path

N_LEFT, N_RIGHT = 100, 50
SPLITS = {"50_50": (50, 50), "80_20": (80, 20), "95_5": (95, 5)}
SEED = 0

out = Path(__file__).parent
sides = ["L"] * N_LEFT + ["R"] * N_RIGHT
random.Random(SEED).shuffle(sides)

with open(out / "schedule.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["episode_index", "side"])
    w.writerows(enumerate(sides))

left = [i for i, s in enumerate(sides) if s == "L"]
right = [i for i, s in enumerate(sides) if s == "R"]
splits = {name: sorted(left[:nl] + right[:nr]) for name, (nl, nr) in SPLITS.items()}
(out / "splits.json").write_text(json.dumps(splits, indent=1))

for name, eps in splits.items():
    print(f'{name}: --dataset.episodes="[{",".join(map(str, eps))}]"')
