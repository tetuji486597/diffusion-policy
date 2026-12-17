#!/bin/bash
# One-time setup on Oscar: Miniforge in ~/miniforge3 (no Oscar modules needed) and a conda env
# with the same LeRobot version used for recording (0.3.4).
# Run on a login node:  bash ~/experiment/oscar/setup_env.sh
set -e

cd ~
if [ ! -d ~/miniforge3 ]; then
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
    rm Miniforge3-Linux-x86_64.sh
fi
source ~/miniforge3/bin/activate

conda env list | grep -q "^lerobot " || conda create -y -n lerobot python=3.10 "ffmpeg=7.1.1"  # torchcodec supports FFmpeg 4-7 only
conda activate lerobot

[ -d lerobot ] || git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 882c80d4  # same commit as the recording laptop
pip install -e .

python -c "import lerobot, torch; print('lerobot ok, torch', torch.__version__)"
