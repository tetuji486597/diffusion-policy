#!/bin/bash
# Train Diffusion Policy on all three splits at once (one GPU job per split).
# Submit from ~/experiment/oscar:  sbatch train_diffusion_v2.sh
# Expects the dataset at ~/cups_pool and splits at ~/experiment/splits_balanced.json.
#SBATCH -J dp_cups_v2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=geforce3090|a5000|a5500
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x_%a_%A.out

SPLITS=(50_50 80_20 95_5)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

source ~/miniforge3/bin/activate
conda activate lerobot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # batch 32 peaks at ~22.5 of 24 GB; avoids fragmentation OOM (no effect on numerics)

EPISODES=$(python -c "import json; print(json.load(open('$HOME/experiment/splits_balanced.json'))['$SPLIT'])" | tr -d ' ')
echo "Training Diffusion Policy on split $SPLIT"

# Every split uses identical settings so only the left/right ratio differs.
# crop_shape keeps most of the 480x640 frame (default 84x84 would discard it); other policy
# settings are defaults (n_obs_steps=2, horizon=16, DDPM).
python -m lerobot.scripts.train \
    --dataset.repo_id=YOUR_HF_USER/cups_pool \
    --dataset.root=$HOME/cups_pool \
    --dataset.episodes="$EPISODES" \
    --dataset.video_backend=pyav \
    --policy.type=diffusion \
    --policy.crop_shape=[432,576] \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir=$HOME/runs/dp_${SPLIT}_v2 \
    --job_name=dp_${SPLIT}_v2 \
    --steps=50000 \
    --batch_size=32 \
    --num_workers=5 \
    --save_freq=10000 \
    --seed=1000
