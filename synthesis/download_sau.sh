#!/bin/bash
# Download the SAU voice from Hugging Face into voices/ and check it.
#   bash synthesis/download_sau.sh                # the voice, 63 MB
#   bash synthesis/download_sau.sh --checkpoint   # also the training checkpoint, 846 MB
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p voices && cd voices
URL=https://huggingface.co/daliusd/lt_LT-sau-medium/resolve/main
FILES=(lt_LT-sau-medium.onnx lt_LT-sau-medium.onnx.json)
if [ "${1:-}" = --checkpoint ]; then FILES+=(lt_LT-sau-medium-e849.ckpt); fi
SUMS=$(curl -fsSL "$URL/SHA256SUMS")
if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
for f in "${FILES[@]}"; do
  curl -fL --retry 3 -o "$f.part" "$URL/$f"
  want=$(awk -v f="$f" '$2 == f {print $1}' <<<"$SUMS")
  if [ "$("${SHA[@]}" "$f.part" | cut -d' ' -f1)" != "$want" ]; then
    echo "$f: checksum differs, try again" >&2; exit 1
  fi
  mv "$f.part" "$f"
  echo "voices/$f"
done
