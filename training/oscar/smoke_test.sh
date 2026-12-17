#!/bin/bash
# Smoke test (gpu-debug, <1 h): ACT 200 steps on 95_5, then Diffusion at batch 32 and 64
# for 300 steps each, to check data loading / the subset fix and measure GPU memory + speed.
# Submit from ~/experiment/oscar:  sbatch smoke_test.sh
#SBATCH -J smoke_cups
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=geforce3090|a5000|a5500
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 00:59:00
#SBATCH -o logs/%x_%j.out

source ~/miniforge3/bin/activate
conda activate lerobot

SPLIT=95_5
EPISODES=$(python -c "import json; print(json.load(open('$HOME/experiment/splits_actual.json'))['$SPLIT'])" | tr -d ' ')
SMOKE=$HOME/runs/smoke
rm -rf "$SMOKE"; mkdir -p "$SMOKE"
nvidia-smi --query-gpu=name,memory.total --format=csv

COMMON=(
    --dataset.repo_id=YOUR_HF_USER/cups_pool
    --dataset.root=$HOME/cups_pool
    --dataset.episodes="$EPISODES"
    --dataset.video_backend=pyav
    --policy.device=cuda
    --policy.push_to_hub=false
    --num_workers=5
    --seed=1000
    --log_freq=50
)

run() {  # run <name> <timeout> args...  — logs peak GPU memory alongside training
    local name=$1 tmo=$2; shift 2
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$SMOKE/$name.mem" &
    local smi=$!
    local t0=$(date +%s)
    timeout "$tmo" python -m lerobot.scripts.train "${COMMON[@]}" \
        --output_dir=$SMOKE/$name --job_name=$name "$@"
    local rc=$?
    kill $smi
    echo "=== $name: exit=$rc wall=$(( $(date +%s) - t0 ))s peak_mem_MiB=$(sort -n "$SMOKE/$name.mem" | tail -1)"
}

run act    12m --policy.type=act --steps=200 --batch_size=8 --save_freq=200
run dp_b32 20m --policy.type=diffusion --policy.crop_shape=[432,576] --steps=300 --batch_size=32 --save_freq=1000000
run dp_b64 20m --policy.type=diffusion --policy.crop_shape=[432,576] --steps=300 --batch_size=64 --save_freq=1000000
