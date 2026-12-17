"""Train the cup-choice policies on a free Kaggle GPU (the fallback for Oscar).

Paste this whole file into one cell of a Kaggle notebook that has:
  - Accelerator: GPU T4 x2      - Internet: on
  - Input: the `cups-pool` dataset made from cups_kaggle.zip
Each run in RUNS gets its own GPU, so two splits train at the same time for the
same quota hours.

1. SMOKE = True, click Run: ~10 min, prints the speed of each run and the
   step count that fits in Kaggle's 12-hour limit.
2. SMOKE = False, set STEPS from step 1, then "Save Version" -> "Save & Run All".
   It runs in the background (browser can be closed). When it finishes, open the
   version's Output tab and download <model>_<split>.zip.

Keep STEPS and BATCH identical for all three splits of a method, so the
left/right ratio is the only thing that differs.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUNS = ["act 50_50", "act 80_20"]  # at most 2 per session (one per GPU)
SMOKE = True
STEPS = {"act": 100_000, "dp": 60_000}  # dp: replace with the number the smoke test suggests
BATCH = {"act": 8, "dp": 32}  # dp: drop to 16 if the smoke test runs out of GPU memory
HOURS = 10.5  # training budget per session, leaving margin under Kaggle's 12 h

DATA = next(Path("/kaggle/input").glob("*/cups_pool")).parent
WORK = Path("/kaggle/working")

# LeRobot 0.3.4, the same commit as the laptop, plus the episode-subset fix.
if not (WORK / ".installed").exists():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "lerobot @ git+https://github.com/huggingface/lerobot.git@882c80d4"], check=True)
    site = subprocess.run([sys.executable, "-c",
                           "import lerobot.datasets.lerobot_dataset as m; print(m.__file__)"],
                          capture_output=True, text=True, check=True).stdout.strip()
    shutil.copy(DATA / "lerobot_dataset.py", site)
    (WORK / ".installed").touch()

splits = json.load(open(DATA / "splits_actual.json"))


def command(model: str, split: str, steps: int) -> list[str]:
    cmd = [
        sys.executable, "-m", "lerobot.scripts.train",
        "--dataset.repo_id=YOUR_HF_USER/cups_pool",
        f"--dataset.root={DATA / 'cups_pool'}",
        f"--dataset.episodes={json.dumps(splits[split]).replace(' ', '')}",
        "--dataset.video_backend=pyav",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--output_dir={WORK / 'runs' / f'{model}_{split}'}",
        f"--job_name={model}_{split}",
        f"--steps={steps}",
        f"--batch_size={BATCH[model]}",
        "--num_workers=2",
        f"--save_freq={max(steps // 5, 1)}",
        f"--log_freq={50 if SMOKE else 500}",
        "--wandb.enable=false",
        "--seed=1000",
    ]
    if model == "act":
        cmd += ["--policy.type=act"]
    else:
        cmd += ["--policy.type=diffusion", "--policy.crop_shape=[432,576]", "--policy.use_amp=true"]
    return cmd


procs = []
for gpu, run in enumerate(RUNS):
    model, split = run.split()
    out = WORK / "runs" / f"{model}_{split}"
    shutil.rmtree(out, ignore_errors=True)  # train refuses to start in an existing output dir
    steps = 300 if SMOKE else STEPS[model]
    log = open(WORK / f"{model}_{split}.log", "w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    procs.append((model, split, steps, time.time(),
                  subprocess.Popen(command(model, split, steps), stdout=log, stderr=subprocess.STDOUT, env=env)))
    print(f"GPU {gpu}: {model} {split}, {steps} steps -> {log.name}")

for model, split, steps, start, p in procs:
    p.wait()
    mins = (time.time() - start) / 60
    log = WORK / f"{model}_{split}.log"
    if p.returncode != 0:
        print(f"\n{model} {split} FAILED after {mins:.0f} min. Last lines of {log.name}:")
        print("".join(open(log).readlines()[-25:]))
        continue
    if SMOKE:
        # Includes startup time, so the estimate is a little conservative.
        per_step = mins * 60 / steps
        fit = int(HOURS * 3600 / per_step) // 1000 * 1000
        print(f"{model} {split}: {per_step:.2f} s/step -> about {fit:,} steps fit in {HOURS} h")
    else:
        ckpts = sorted((WORK / "runs" / f"{model}_{split}" / "checkpoints").glob("[0-9]*"))
        shutil.make_archive(str(WORK / f"{model}_{split}"), "zip", ckpts[-1] / "pretrained_model")
        print(f"{model} {split}: done in {mins / 60:.1f} h -> {model}_{split}.zip")

if not SMOKE:
    shutil.rmtree(WORK / "runs", ignore_errors=True)  # keep the Output tab to just the zips and logs
