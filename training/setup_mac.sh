#!/bin/bash
# One-time setup for training on an Apple Silicon Mac (GPU through PyTorch's "mps" backend).
# Run from the repository root:  bash training/setup_mac.sh
# Needs Xcode command line tools (xcode-select --install) and uv (or python3 -m venv + pip).
#
# Measured on an M5 Pro (20 GPU cores, 48 GB): ~1.7 s per step of 32 short clips with bf16-mixed
# (~2.9 s on all of SING SAU, whose longer clips pad the batches),
# ~2.75 s in full precision; training uses ~4 GB of memory. About 4x slower than an H100.
set -euo pipefail

[ -d ../piper1-gpl ] || git clone https://github.com/OHF-voice/piper1-gpl.git ../piper1-gpl
if command -v uv >/dev/null; then
  uv venv --python 3.12 .venv-train
  PIP=(uv pip install --python .venv-train)
else
  python3 -m venv .venv-train
  PIP=(.venv-train/bin/pip install)
fi
# PyTorch 2.16 removed torch.jit.script, which Piper's VITS code uses; 2.9 works on mps.
"${PIP[@]}" -e '../piper1-gpl[train]' "torch==2.9.*" torchaudio==2.9.* -r training/requirements.txt
source .venv-train/bin/activate
(cd ../piper1-gpl && ./build_monotonic_align.sh && python3 setup.py build_ext --inplace)

python3 -c "import torch; print('torch', torch.__version__, '- Apple GPU (mps) available:', torch.backends.mps.is_available())"
