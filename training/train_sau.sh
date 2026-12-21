#!/bin/bash
# Train (or continue training) the SING SAU voice. Same command to start and to resume;
# Ctrl-C stops it cleanly, losing at most the epoch in progress (~14 min on an M5 Pro).
#   bash training/train_sau.sh
# Needs: training/setup_mac.sh (or setup_cloud.sh), data/sau from prepare_sing.py,
# and the base checkpoint: bash training/download_base.sh pl-m
# Don't change EPOCHS or BATCH between restarts: the learning rate anneals over EPOCHS.
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash training/train.sh lt_sau data/sau \
  "checkpoints/pl/pl_PL/darkman/medium/epoch=1999-step=92000.ckpt" 850 32
