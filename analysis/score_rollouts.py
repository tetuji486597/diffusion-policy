"""Score the robot test rollouts and compare each model's left/right ratio to its training split.

Each rollout is scored from the base joint (shoulder_pan), the same way the demos were
labelled by build_splits.py: the side of the largest swing from the start decides the
choice (L below -15 deg, R above +15 deg, otherwise "neither"). The largest swing, not
the final position, because some demos (96, 150) reached the cup and then started back
home before time ran out, and a policy may copy that. A rollout that crossed from one
side to the other is also flagged as a switch, and one whose shoulder never lifted
toward a cup is flagged as no reach.

Usage: python score_rollouts.py [--pilot]
  -> prints a table, writes eval_results.csv here, and eval_calibration.png if matplotlib is installed.
"""

import csv
import math
import sys
from pathlib import Path

import pandas as pd

SIDE_DEG = 15
# Only the first 200 actions count (10 s at 20 Hz, the demo length). Diffusion rollouts run longer
# in wall-clock time because the laptop pauses to think between chunks; this keeps the two
# methods on the same budget of moves.
MAX_FRAMES = 120  # = eval_block.ps1 -MaxSteps (cut from 200: every pilot run had picked a side by move 68)
REACH_LIFT_DEG = -40  # shoulder_lift sits near -99 at home and around +15 over a cup
TRAINED_RIGHT = {"50_50": 0.50, "80_20": 0.20, "95_5": 0.05}

pilot = "--pilot" in sys.argv
prefix = "eval_pilot_" if pilot else "eval_"
base = Path.home() / ".cache/huggingface/lerobot/YOUR_HF_USER"
out = Path(__file__).parent


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def score_episode(path: Path) -> dict:
    st = pd.DataFrame(pd.read_parquet(path, columns=["observation.state"])["observation.state"].tolist())
    st = st.iloc[:MAX_FRAMES]
    pan, lift = st[0], st[1]
    swing = (pan - pan.iloc[0])[(pan - pan.iloc[0]).abs().idxmax()]
    choice = "L" if swing < -SIDE_DEG else "R" if swing > SIDE_DEG else "neither"
    switched = (pan < -SIDE_DEG).any() and (pan > SIDE_DEG).any()
    return {"choice": choice, "switched": switched, "reached": bool((lift > REACH_LIFT_DEG).any())}


rows = []
for d in sorted(base.glob(prefix + "*")):
    name = d.name[len(prefix):]
    model, split = name.split("_", 1)
    if split not in TRAINED_RIGHT:
        continue
    eps = [score_episode(p) for p in sorted((d / "data").glob("chunk-*/episode_*.parquet"))]
    n = len(eps)
    left = sum(e["choice"] == "L" for e in eps)
    right = sum(e["choice"] == "R" for e in eps)
    neither = n - left - right
    lo, hi = wilson(right, left + right)
    rows.append({
        "model": model, "split": split, "rollouts": n, "left": left, "right": right, "neither": neither,
        "switched": sum(e["switched"] for e in eps), "no_reach": sum(not e["reached"] for e in eps),
        "trained_right": TRAINED_RIGHT[split],
        "robot_right": right / (left + right) if left + right else math.nan,
        "ci_low": lo, "ci_high": hi,
    })

if not rows:
    sys.exit(f"No {prefix}* datasets found in {base}")

df = pd.DataFrame(rows)
df["trained_inside_ci"] = (df.trained_right >= df.ci_low) & (df.trained_right <= df.ci_high)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print("\nrobot_right = right / (left + right); ci = 95% Wilson interval; neither/switched/no_reach are counts.")

name = "eval_pilot_results.csv" if pilot else "eval_results.csv"
df.to_csv(out / name, index=False)

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the plot (pip install matplotlib to get it).")
else:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=1, label="matches training ratio")
    for (model, g), dx in zip(df.groupby("model"), (-0.006, 0.006)):
        ax.errorbar(g.trained_right + dx, g.robot_right,
                    yerr=[g.robot_right - g.ci_low, g.ci_high - g.robot_right],
                    fmt="o", capsize=4, label={"act": "ACT", "dp": "Diffusion"}.get(model, model))
    ax.set_xlabel("Fraction of RIGHT demos in training split")
    ax.set_ylabel("Fraction of rollouts that chose RIGHT")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 0.6)
    ax.legend()
    fig.tight_layout()
    png = out / ("eval_pilot_calibration.png" if pilot else "eval_calibration.png")
    fig.savefig(png, dpi=150)
    print(f"Plot saved to {png}")
