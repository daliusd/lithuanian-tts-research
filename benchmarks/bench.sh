#!/bin/bash
# CPU benchmark: time each engine on the Little Prince excerpt.
# Set the variables to where you put the environments and voices (see synthesis/README.md).
# Output: engine <TAB> wall seconds <TAB> audio seconds   (needs ffprobe)
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
KIRTIS=${KIRTIS:-.venv-kirtis/bin/kirtis}
PIPER_PY=${PIPER_PY:-.venv-piper/bin/python}
SHERPA_PY=${SHERPA_PY:-.venv-sherpa/bin/python}
T5_PY=${T5_PY:-.venv-t5/bin/python}
VOICES=${VOICES:-voices}                    # lt_LT-reginute1-medium.onnx, lt_LT-ingute-medium.onnx
SHERPA_DIR=${SHERPA_DIR:-voices/sherpa-ingute}
LIEPA_DIR=${LIEPA_DIR:-programos}           # LIEPA voices folder
XVEC=${XVEC:-validation.parquet}
OUT=${OUT:-$PWD/bench-out}; mkdir -p "$OUT"
TXT=$REPO/texts/mazasis-princas.txt; ACC=$REPO/texts/mazasis-princas.accented.txt

now() { python3 -c 'import time;print(time.time())'; }
dur() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1" 2>/dev/null; }
t() { local name=$1 out=$2; shift 2; local s; s=$(now); "$@" >/dev/null 2>&1; local e; e=$(now)
      local d=-; [ -f "$out" ] && d=$(printf %.1f "$(dur "$out")")
      printf "%s\t%.1f\t%s\n" "$name" "$(echo "$e - $s" | bc)" "$d"; }

t kirtis-accent /dev/null "$KIRTIS" accent --mode ensemble --user-lexicon "$REPO/lexicon/lt-stress-fixes.json" --file "$TXT"
t piper-reginute "$OUT/reginute.wav" "$PIPER_PY" "$REPO/synthesis/piper_accented.py" "$VOICES/lt_LT-reginute1-medium.onnx" "$ACC" "$OUT/reginute.wav"
t piper-ingute "$OUT/ingute.wav" "$PIPER_PY" "$REPO/synthesis/piper_accented.py" "$VOICES/lt_LT-ingute-medium.onnx" "$ACC" "$OUT/ingute.wav"
t sherpa-onnx-ingute "$OUT/sherpa.wav" "$SHERPA_PY" "$REPO/synthesis/sherpa_tts.py" "$SHERPA_DIR" "$TXT" "$OUT/sherpa.wav"
iconv -f UTF-8 -t CP1257 "$TXT" > "$OUT/text.cp1257.txt"
(cd "$LIEPA_DIR" && t liepa-regina "$OUT/liepa.wav" "$REPO/synthesis/liepa/liepa_say" ./Regina/ "$OUT/text.cp1257.txt" "$OUT/liepa.wav")
t speecht5 "$OUT/speecht5.wav" "$T5_PY" "$REPO/synthesis/speecht5_tts.py" Arch10/speecht5_tts_voxpopuli_lt "$TXT" "$XVEC" "$OUT/speecht5.wav"
