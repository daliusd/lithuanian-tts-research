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
#
# Stop it any time (Ctrl-C) and run the same command again: it resumes from
# runs/NAME/.../last.ckpt, written after every epoch, with optimizer and learning-rate schedule.
# Keep EPOCHS and BATCH the same when resuming: the learning rate anneals over EPOCHS.
#
# On a Mac (setup_mac.sh) it trains on the Apple GPU; PRECISION defaults to bf16-mixed there
# (~1.6x faster than 32; set PRECISION=32 if losses turn to nan).
# VAL_SPLIT (default 0.02) is the share of clips kept out of training for val_mel; Piper's own
# default, 0.1, would leave out over an hour of a 12 h corpus.
set -euo pipefail
# On a Mac, keep it from sleeping for as long as training runs (locking the screen is fine).
if [ "$(uname)" = Darwin ] && [ -z "${TRAIN_CAFFEINATED:-}" ]; then
  export TRAIN_CAFFEINATED=1
  exec caffeinate -i bash "$0" "$@"
fi
NAME=$1; DATA=$2; BASE=$3; EPOCHS=${4:-2000}; BATCH=${5:-32}
HERE=$(cd "$(dirname "$0")" && pwd)
source .venv-train/bin/activate
SPEAKERS=$(awk -F'|' 'NF==3{print $2}' "$DATA/metadata.csv" | sort -u | wc -l | tr -d ' ')
EXTRA=()
if [ "$SPEAKERS" -gt 1 ]; then EXTRA+=(--model.num_speakers "$SPEAKERS"); fi
if [ "$(uname)" = Darwin ]; then
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  EXTRA+=(--trainer.accelerator mps --data.num_workers 8 --trainer.precision "${PRECISION:-bf16-mixed}")
elif [ -n "${PRECISION:-}" ]; then
  EXTRA+=(--trainer.precision "$PRECISION")
fi
# Piper names cache files by row number + the first ~48 characters of the phonemes, so after
# metadata.csv or the wavs change it can reuse stale phonemes/audio: start the cache afresh.
CACHE=runs/$NAME/cache
STAMP=$( (cat "$DATA/metadata.csv"; ls -ln "$DATA/wavs") | shasum | cut -d' ' -f1)
if [ -d "$CACHE" ] && [ "$(cat "$CACHE/.data_stamp" 2>/dev/null)" != "$STAMP" ]; then
  echo "data changed since the cache was built: clearing $CACHE"
  rm -rf "$CACHE"
fi
mkdir -p "$CACHE"; echo "$STAMP" > "$CACHE/.data_stamp"
LAST=$(ls -t runs/"$NAME"/lightning_logs/version_*/checkpoints/last.ckpt 2>/dev/null | head -1 || true)
if [ -n "$LAST" ]; then
  echo "resuming from $LAST"
  EXTRA+=(--ckpt_path "$LAST")
else
  EXTRA+=(--model.warmstart_ckpt "$BASE")
fi

python3 -m piper_tts.train fit \
  --data.voice_name "$NAME" \
  --data.csv_path "$DATA/metadata.csv" \
  --data.audio_dir "$DATA/wavs" \
  --data.phoneme_type text \
  --data.phonemes_path "$HERE/lt_phoneme_id_map.json" \
  --data.espeak_voice lt \
  --data.cache_dir "$CACHE" \
  --data.config_path "runs/$NAME/$NAME.onnx.json" \
  --data.batch_size "$BATCH" \
  --data.validation_split "${VAL_SPLIT:-0.02}" \
  --model.sample_rate 22050 \
  --trainer.max_epochs "$EPOCHS" \
  --trainer.default_root_dir "runs/$NAME" \
  "${EXTRA[@]}"
