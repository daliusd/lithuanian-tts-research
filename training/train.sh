#!/bin/bash
# Fine-tune a Lithuanian Piper voice on a GPU.
#   bash training/train.sh NAME DATA_DIR BASE_CKPT [EPOCHS] [BATCH]
# e.g.
#   python training/prepare_liepa.py --speakers Edvardas --out data/edvardas
#   bash training/download_base.sh pl-m
#   bash training/train.sh lt_edvardas data/edvardas checkpoints/pl/pl_PL/darkman/medium/*.ckpt 2000 32
#
# Piper's guide: fine-tunes on under ~5 h of audio -> ~2,000 epochs; ~10-15 h -> 650-850.
# Multi-speaker data (prepare_liepa.py with several --speakers) needs --data.num_speakers below.
set -euo pipefail
NAME=$1; DATA=$2; BASE=$3; EPOCHS=${4:-2000}; BATCH=${5:-32}
HERE=$(cd "$(dirname "$0")" && pwd)
source .venv-train/bin/activate
SPEAKERS=$(awk -F'|' 'NF==3{print $2}' "$DATA/metadata.csv" | sort -u | wc -l | tr -d ' ')
EXTRA=()
if [ "$SPEAKERS" -gt 1 ]; then EXTRA+=(--model.num_speakers "$SPEAKERS"); fi

python3 -m piper_tts.train fit \
  --data.voice_name "$NAME" \
  --data.csv_path "$DATA/metadata.csv" \
  --data.audio_dir "$DATA/wavs" \
  --data.phoneme_type text \
  --data.phonemes_path "$HERE/lt_phoneme_id_map.json" \
  --data.espeak_voice lt \
  --data.cache_dir "runs/$NAME/cache" \
  --data.config_path "runs/$NAME/$NAME.onnx.json" \
  --data.batch_size "$BATCH" \
  --model.sample_rate 22050 \
  --model.warmstart_ckpt "$BASE" \
  --trainer.max_epochs "$EPOCHS" \
  --trainer.default_root_dir "runs/$NAME" \
  "${EXTRA[@]}"
