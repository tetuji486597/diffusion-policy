#!/bin/bash
# Train ACT on all three splits at once (one GPU job per split).
# Submit from ~/experiment/oscar:  sbatch train_act_v2.sh
# Expects the dataset at ~/cups_pool and splits at ~/experiment/splits_balanced.json.
#SBATCH -J act_cups_v2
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

EPISODES=$(python -c "import json; print(json.load(open('$HOME/experiment/splits_balanced.json'))['$SPLIT'])" | tr -d ' ')
echo "Training ACT on split $SPLIT"

# Every split uses identical settings so only the left/right ratio differs.
python -m lerobot.scripts.train \
    --dataset.repo_id=YOUR_HF_USER/cups_pool \
    --dataset.root=$HOME/cups_pool \
    --dataset.episodes="$EPISODES" \
    --dataset.video_backend=pyav \
    --policy.type=act \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir=$HOME/runs/act_${SPLIT}_v2 \
    --job_name=act_${SPLIT}_v2 \
    --steps=60000 \
    --batch_size=8 \
    --num_workers=5 \
    --save_freq=20000 \
    --seed=1000
