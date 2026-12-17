"""Build the results report (a single self-contained HTML page) from results/analysis.json.

Usage (after analyze_results.py):  python report/build_report.py
Writes report/left_cup_right_cup.html with the data and camera frames embedded.
"""

import base64
import json
from pathlib import Path

HERE = Path(__file__).parent
EXP = HERE.parent
A = json.load(open(EXP / "results/analysis.json"))
FIGS = EXP / "results/figs"

# Block timeline, from run_journal.md (start/end wall-clock, rollouts added, outcome)
TIMELINE = [
    # model_split, start, end, added, status, note
    ("dp_80_20", "23:06:11", "23:06:16", 0, "crash", "Launcher picked the wrong Python environment"),
    ("dp_80_20", "23:08:05", "23:19:53", 17, "ok", ""),
    ("act_95_5", "23:33:47", "23:47:38", 34, "ok", "Paused afterwards to fix the reset knocking cups"),
    ("act_80_20", "23:48:30", "23:55:49", 17, "ok", ""),
    ("act_50_50", "23:56:57", "24:03:56", 17, "ok", ""),
    ("dp_95_5", "24:04:22", "24:27:18", 34, "ok", ""),
    ("dp_50_50", "24:27:47", "24:28:15", 0, "crash", "Stopped by the computer running low on memory"),
    ("dp_50_50", "24:31:51", "24:42:05", 17, "ok", ""),
    ("dp_80_20", "24:42:35", "24:52:42", 17, "ok", ""),
    ("act_50_50", "24:53:05", "24:59:26", 17, "ok", ""),
    ("act_80_20", "24:59:48", "25:06:07", 17, "ok", ""),
    ("dp_95_5", "25:06:30", "25:26:10", 33, "ok", ""),
    ("act_95_5", "25:26:38", "25:38:39", 33, "ok", ""),
    ("dp_50_50", "25:39:06", "25:49:14", 17, "ok", ""),
    ("dp_95_5", "25:49:47", "26:09:42", 33, "ok", ""),
    ("dp_50_50", "26:18:04", "26:18:22", 0, "crash", "Gripper motor did not answer"),
    ("dp_50_50", "26:22:17", "26:22:39", 0, "crash", "Hand-eye camera gave 160 px frames"),
    ("dp_50_50", "26:27:04", "26:35:21", 12, "partial", "Hand-eye camera stopped mid-block"),
    ("dp_50_50", "26:35:49", "26:36:10", 0, "crash", "Hand-eye camera not found"),
    ("dp_50_50", "26:38:16", "26:38:37", 0, "crash", "Hand-eye camera not found"),
    ("dp_50_50", "26:46:16", "26:49:15", 4, "ok", "After re-plugging the camera"),
    ("act_50_50", "26:52:58", "26:54:08", 2, "partial", "Hand-eye camera dropped again"),
    ("act_50_50", "27:00:41", "27:01:06", 0, "crash", "Hand-eye camera timed out; run ended"),
]


def mins(t):
    h, m, s = map(int, t.split(":"))
    return round(h * 60 + m + s / 60 - 23 * 60, 2)  # minutes after 23:00 on 6 Dec


def side_code(c):
    return {"L": 0, "R": 2, "neither": 1}[c]


rows = []
for r in A["rollouts"]:
    rows.append([
        f"{r['model']}_{r['split']}", r["episode"], r["round"], side_code(r["choice"]), r["decide_frame"],
        r["first_plan_lean8"], r["dwell_pan"], r["final_pan"],
        r["cup_video"]["right cup"], r["cup_live"]["right cup"], r["cup_video"]["left cup"], r["cup_live"]["left cup"],
        int(r["cup_flag_both"]), int(r["colour_cast"]), side_code(r["dwell_choice"]), side_code(r["final_choice"]),
        r["start_obs"][2] if r["start_obs"] else None,
    ])

traj = {k: [t[::2] for t in v] for k, v in A["traj"].items()}
demo_traj = {"L": [], "R": []}
demo_decide = {"L": [], "R": []}
for d, t in zip(A["demos"], A["demo_traj"]):
    if d["label"] in ("L", "R"):
        t = (t + [t[-1]] * 120)[:120]
        demo_traj[d["label"]].append(t[::2])
        if d["decide_after_onset"] is not None:
            demo_decide[d["label"]].append(d["decide_after_onset"])

data = {
    "summary": A["summary"], "pairs": A["pairs"], "predictors": A["predictors"], "pilots": A["pilots"],
    "rows": rows, "traj": traj, "demoTraj": demo_traj, "demoDecide": demo_decide,
    "timeline": [[m, mins(a), mins(b), n, s, note] for m, a, b, n, s, note in TIMELINE],
    "timing": A["timing"],
}

html = (HERE / "template.html").read_text(encoding="utf-8")
html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")))
for p in sorted(FIGS.glob("*.jpg")):
    html = html.replace(f"__IMG_{p.stem}__", "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode())
out = HERE / "left_cup_right_cup.html"
out.write_text(html, encoding="utf-8")
print("wrote", out, round(out.stat().st_size / 1e6, 2), "MB")
missing = [s for s in html.split("__IMG_")[1:]]
if missing:
    print("missing images:", [m.split("__")[0] for m in missing])
