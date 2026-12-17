"""One-minute camera check before a robot test session.

Grabs one frame from each camera with exactly the settings eval_block.ps1 uses and compares
it with the demos' first frames (arm at home). Catches the two things that silently ruin a
session: Windows swapping the camera numbers, and a camera or the cups having moved.

Usage (follower AT HOME, i.e. resting where it sits between runs, nothing else using the cameras,
room lit the way it was during recording):
  python preflight.py            -> prints PASS/CHECK per camera, saves preflight.png here
  python preflight.py --swap     -> tries the camera numbers the other way round

Look at preflight.png too: each row is demo | now | the two blended. Cups and tape should
line up in the blend.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).parent
# Same as eval_block.ps1. If you change the indices there, change them here.
INDEX = {"fixed": 1, "handeye": 2}
if "--swap" in sys.argv:
    INDEX = {"fixed": 2, "handeye": 1}
ROTATION = {"fixed": Cv2Rotation.ROTATE_180, "handeye": Cv2Rotation.NO_ROTATION}
MAX_SHIFT_PX = 20  # overhead view moved more than this -> check camera / cups
REF_EPISODES = [120, 125, 130, 135, 140, 145, 150]  # the last recording session


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (160, 120)).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = gray(a), gray(b)
    a, b = (a - a.mean()) / (a.std() + 1e-6), (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())


# Reference: median of the demos' first frames, per camera
ds = LeRobotDataset("YOUR_HF_USER/cups_pool", episodes=REF_EPISODES, video_backend="pyav")
ref = {}
for cam in INDEX:
    frames = [ds[int(ds.episode_data_index["from"][j])][f"observation.images.{cam}"] for j in range(len(REF_EPISODES))]
    ref[cam] = (np.median(np.stack([f.permute(1, 2, 0).numpy() for f in frames]), 0) * 255).astype(np.uint8)

live = {}
for cam, idx in INDEX.items():
    c = OpenCVCamera(OpenCVCameraConfig(index_or_path=idx, width=640, height=480, fps=30, rotation=ROTATION[cam]))
    c.connect()
    # Auto white balance needs a few seconds after the camera turns on (the first demo of every
    # recording session is visibly orange because of this), so read for 4 s and keep the last frame.
    t_end = time.time() + 4
    while time.time() < t_end:
        live[cam] = c.read()
    c.disconnect()

ok = True
rows = []
for cam in INDEX:
    other = "handeye" if cam == "fixed" else "fixed"
    same, cross = similarity(live[cam], ref[cam]), similarity(live[cam], ref[other])
    (dx, dy), _ = cv2.phaseCorrelate(gray(ref[cam]), gray(live[cam]))
    shift = float(np.hypot(dx, dy)) * 4  # gray() is 1/4 scale
    bright = live[cam].mean() / max(ref[cam].mean(), 1)
    # Colour warmth: red/blue balance relative to the demos (lamps vs daylight, white balance)
    warm = (live[cam][..., 0].mean() / max(live[cam][..., 2].mean(), 1)) / (ref[cam][..., 0].mean() / max(ref[cam][..., 2].mean(), 1))
    problems = []
    if cross > same:
        problems.append(f"looks more like the {other} camera -> numbers swapped (try --swap), or the arm isn't at home")
    if cam == "fixed" and shift > MAX_SHIFT_PX:
        problems.append(f"view shifted {shift:.0f} px from the demos -> camera or cups moved?")
    if not 0.7 < bright < 1.3:
        problems.append(f"brightness {bright:.2f}x the demos -> lighting differs")
    if not 0.85 < warm < 1.15:
        problems.append(f"colour {'warmer' if warm > 1 else 'cooler'} than the demos ({warm:.2f}x red/blue) -> "
                        "use the lighting you recorded with (same lamps/ceiling lights, blinds, time of day)")
    ok &= not problems
    print(f"{cam:8s} (index {INDEX[cam]}): match demo {same:.2f} vs other camera {cross:.2f}, "
          f"shift {shift:.0f} px, brightness {bright:.2f}x, colour {warm:.2f}x -> {'PASS' if not problems else 'CHECK'}")
    for p in problems:
        print("   -", p)
    blend = cv2.addWeighted(ref[cam], 0.5, live[cam], 0.5, 0)
    rows.append(np.hstack([ref[cam], live[cam], blend]))

out = HERE / "preflight.png"
cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print("\nRESULT:", "PASS" if ok else "CHECK the items above", f"| picture: {out}")
