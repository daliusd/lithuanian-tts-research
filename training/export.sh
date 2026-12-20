#!/bin/bash
# Export a trained checkpoint to ONNX and switch its config to Piper's built-in
# Lithuanian phonemizer, so `piper` and synthesis/piper_accented.py can use it.
#   bash training/export.sh NAME path/to/checkpoint.ckpt
set -euo pipefail
NAME=$1; CKPT=$2
source .venv-train/bin/activate
mkdir -p voices
python3 -m piper_tts.train.export_onnx --checkpoint "$CKPT" --output-file "voices/$NAME.onnx"
python3 - "$NAME" <<'PY'
import json, sys
name = sys.argv[1]
c = json.load(open(f"runs/{name}/{name}.onnx.json", encoding="utf-8"))
c["phoneme_type"] = "lithuanian"          # Piper >= 1.9 phonemizes Lithuanian itself
c.setdefault("espeak", {})["voice"] = "lt"
json.dump(c, open(f"voices/{name}.onnx.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"voices/{name}.onnx + .onnx.json ready")
PY
