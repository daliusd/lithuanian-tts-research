#!/bin/bash
# One-time setup on a fresh cloud GPU machine (Ubuntu 22.04/24.04 with NVIDIA driver + CUDA).
# Run from the repository root:  bash training/setup_cloud.sh
set -euo pipefail
sudo apt-get update && sudo apt-get install -y build-essential cmake ninja-build python3-venv python3-dev git ffmpeg

# Piper training code (GPL-3.0) next to this repo
[ -d ../piper1-gpl ] || git clone https://github.com/OHF-voice/piper1-gpl.git ../piper1-gpl
python3 -m venv .venv-train
source .venv-train/bin/activate
pip install --upgrade pip
pip install -e '../piper1-gpl[train]'
(cd ../piper1-gpl && ./build_monotonic_align.sh && python3 setup.py build_ext --inplace)
pip install -r training/requirements.txt

python3 -c "import torch; print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
