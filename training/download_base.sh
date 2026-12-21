#!/bin/bash
# Download a Piper "medium" checkpoint to warm-start from.
# Reginutė (the first Lithuanian Piper voice) started from ru_RU irina; listeners hear a
# slight Russian colouring in it, so trying other bases is one of the experiments here.
#   bash training/download_base.sh ru   # ru_RU irina medium (what Reginutė used)
#   bash training/download_base.sh pl-f # pl_PL gosia medium (female)
#   bash training/download_base.sh pl-m # pl_PL darkman medium (male)
#   bash training/download_base.sh en   # en_US lessac medium
set -euo pipefail
BASE=${1:-ru}
mkdir -p checkpoints
case $BASE in
  ru) F="ru/ru_RU/irina/medium/epoch=4139-step=929464.ckpt" ;;
  en) F="en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt" ;;
  pl-f) F="pl/pl_PL/gosia/medium/epoch=1999-step=92000.ckpt" ;;
  pl-m) F="pl/pl_PL/darkman/medium/epoch=1999-step=92000.ckpt" ;;
  *)  echo "Pick a file from https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main and set F"; exit 1 ;;
esac
if command -v huggingface-cli >/dev/null; then
  huggingface-cli download rhasspy/piper-checkpoints "$F" --repo-type dataset --local-dir checkpoints/
else
  mkdir -p "checkpoints/$(dirname "$F")"
  curl -fL --retry 3 -C - -o "checkpoints/$F" \
    "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/${F//=/%3D}"
fi
find checkpoints -name '*.ckpt'
