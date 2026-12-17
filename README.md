# Do Robots Remember the Rare Choice?

CSCI 2470 final project. Gordon Jin, Tanush Garg, Alexander Kaneko.

**Code:** https://github.com/tetuji486597/diffusion-policy

**Write-up:** [`docs/final_report.pdf`](docs/final_report.pdf) · **Slides:** [`docs/final_presentation.pptx`](docs/final_presentation.pptx)

Two identical cups sit on a table and an SO-101 robot arm reaches for one of them. Either cup is correct. We recorded human demonstrations that go to the left or right cup in known proportions, trained ACT and Diffusion Policy on 50/50, 80/20 and 95/5 (left/right) training sets, and ran each trained policy on the real arm to see whether it reproduces its training ratio. None did.

## Folder layout

| Folder | What's in it |
|---|---|
| `docs/` | Final report (PDF) and presentation slides |
| `splits/` | Recording schedule, demo labels and the training splits |
| `training/` | Oscar and Kaggle training scripts, the exact config of each of the six trained models, offline model checks |
| `evaluation/` | Scripts that ran the robot tests and checked each block |
| `analysis/` | Scoring, statistics and the report builder |
| `lerobot_patch/` | Our changes to LeRobot, as a patch |

## Setup

Everything is built on [LeRobot](https://github.com/huggingface/lerobot) 0.3.4, commit `882c80d4`, with our patch applied:

```
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 882c80d4
git apply ../lerobot_patch/lerobot_changes.patch
pip install -e .
```

The patch (`lerobot_patch/changed_files.txt` lists the files) mainly changes:

- **`record.py`**
  - `--start_pose`: glide to a fixed ready pose before each rollout.
  - `--max_steps`: a fixed 120-step budget.
  - A lift-away move after each rollout.
  - The reset holds the arm still.
  - A per-rollout log at `meta/rollout_log.jsonl`, covering timing, start pose and every planned action chunk.
  - Flush-denormal for fast CPU inference.
- **`datasets/lerobot_dataset.py`**
  - A fix for training on a subset of episodes.
  - H.264 video encoding.
- **`robots/utils.py`:** `max_relative_target` accepts integers.
- **Other files:** small Windows fixes.

Hardware: SO-101 follower and leader arms, an overhead camera and a wrist camera, recorded and run at 20 Hz on a Windows laptop (CPU only). Training ran on Brown's Oscar cluster.

## Pipeline

1. **Record demos:** `splits/record_fresh.ps1`, `record_continue.ps1`, following `schedule.csv`. That gave 151 demos: 100 left, 50 right, 1 unusable.
2. **Label and split:** `splits/build_splits.py` labels each demo by its largest base-joint swing (more than 15°), giving `labels.csv`. It then builds `splits_balanced.json`, three sets of 100 demos with left and right spread evenly across recording sessions.
   - `splits_v1_confounded.json` is our first version. It took demos in recording order, so the model could tell the side from the recording session.
   - We kept it to document the problem; the reported models were not trained on it.
3. **Train** on Oscar (Slurm GPU jobs, one array task per split). Run `setup_env.sh` once first.
   - **Reported models:** `train_act_v2.sh` and `train_diffusion_v2.sh`, on `splits_balanced.json`.
     - ACT: 60k steps, batch 8.
     - Diffusion Policy: 50k steps, batch 32, crop 432x576.
     - Both use seed 1000.
     - Each model's exact settings are also saved in `training/model_configs/<model>/`.
   - **First version:** `train_act.sh` and `train_diffusion.sh` trained on the confounded v1 splits (ACT 100k steps, Diffusion 80k). Kept for the record; not used for reported results.
   - `smoke_test.sh` is a short GPU check of data loading, memory and speed.
   - `training/kaggle/kaggle_train.py` was a backup route that wasn't used for the final models.
4. **Check models offline:** `training/check_models.py` checks files, splits, planning speed, reach, and whether the model can tell a demo's side from its opening frames. `training/preflight.py` checks the cameras and cup positions before a test session.
5. **Run the robot tests:**
   - `evaluation/make_eval_schedule.py` writes `eval_schedule.csv`: 400 rollouts over three rounds, interleaving the six policies.
   - `evaluation/eval_block.ps1` runs one block. Example: `eval_block.ps1 -Model dp -Split 80_20 -Episodes 17`.
   - `evaluation/check_block.py` checks each block for rollout count, settings, start pose, videos and cup positions.
   - The run was automated by an AI agent following `AUTORUN_PROMPT.md`.
6. **Score and analyse:**
   - `analysis/score_rollouts.py` is the scoring rule fixed before testing. It writes `eval_results.csv`.
   - `analysis/analyze_results.py` computes all statistics, robustness checks and camera stills into `results/`.
   - `analysis/report/build_report.py` builds the HTML report from those.

## Results

321 of 400 planned rollouts were recorded. The run ended early when the wrist camera's USB connection failed.

| Policy | Rollouts | Right cup in training | Right cup by robot (95% CI) |
|---|---|---|---|
| ACT 50/50 | 36 | 50% | 100% (90–100%) |
| ACT 80/20 | 34 | 20% | 100% (90–100%) |
| ACT 95/5 | 67 | 5% | 30% (20–42%) |
| Diffusion 50/50 | 50 | 50% | 14% (7–26%) |
| Diffusion 80/20 | 34 | 20% | 91% (77–97%) |
| Diffusion 95/5 | 100 | 5% | 11% (6–19%) |

## Not included

This folder holds code only. The demonstration and rollout datasets (camera video), the trained model weights, the run logs and the generated results are not included. The six models are ACT and Diffusion Policy checkpoints of about 0.2–1 GB each; their configs are in `training/model_configs/`. We can provide the data and weights on request.
