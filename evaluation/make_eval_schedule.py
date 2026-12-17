"""Shuffled order for the robot test blocks.

Every round runs one block of each model, in a fresh random order, so slow drift
(light, cup position, arm wear) is spread evenly over all models instead of
lining up with whichever model happened to be tested last.

Rollouts per model: 50 for the 50_50 and 80_20 splits (enough to tell "matches the
ratio" from "collapses to one side"), 100 for 95_5 (telling ~5% right from 0% right
needs ~100 tries). Split over 3 rounds.

Usage: python make_eval_schedule.py  -> writes eval_schedule.csv here and prints it.
"""

import csv
import random
from pathlib import Path

ROLLOUTS = {"50_50": 50, "80_20": 50, "95_5": 100}
MODELS = [(m, s) for m in ("act", "dp") for s in ROLLOUTS]
ROUNDS = 3
SEED = 0


def per_round(total: int) -> list[int]:
    """Split total into ROUNDS near-equal blocks, larger ones first (50 -> 17, 17, 16)."""
    return [total // ROUNDS + (1 if r < total % ROUNDS else 0) for r in range(ROUNDS)]


rng = random.Random(SEED)
rows = []
for r in range(ROUNDS):
    order = MODELS[:]
    rng.shuffle(order)
    rows += [(r + 1, i + 1, m, s, per_round(ROLLOUTS[s])[r]) for i, (m, s) in enumerate(order)]

out = Path(__file__).parent / "eval_schedule.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["round", "block", "model", "split", "episodes"])
    w.writerows(rows)

for r in range(1, ROUNDS + 1):
    print(f"ROUND {r}")
    for rnd, block, model, split, n in rows:
        if rnd == r:
            print(f"  {block}. .\\eval_block.ps1 -Model {model} -Split {split} -Episodes {n}")
