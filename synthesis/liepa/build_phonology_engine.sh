#!/bin/bash
# Build LIEPA's stress engine (phonology_engine, BSD; the native code is from the LIEPA synthesizer)
# for macOS or Linux and install it into .venv-kirtis, for synthesis/accent.py.
#   bash synthesis/liepa/build_phonology_engine.sh [checkout dir, default ~/projects/phonology_engine]
# The PyPI wheel ships only Linux x86 and Windows binaries; this builds the library from source and
# teaches the loader about macOS.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
SRC=${1:-$HOME/projects/phonology_engine}
[ -d "$SRC" ] || git clone https://github.com/aleksas/phonology_engine "$SRC"
cd "$SRC/native/source"
OS=$(uname)
if [ "$OS" = Darwin ]; then DIR=Darwin; LIB=libPhonologyEngine.dylib; SHARED=-dynamiclib
else DIR=Linux_$(uname -m); LIB=libPhonologyEngine.so; SHARED=-shared; fi
mkdir -p "$SRC/phonology_engine/$DIR"
c++ -fPIC -O2 -w -std=c++11 -I ../include/ -I "$HERE/shim" $SHARED -o "$SRC/phonology_engine/$DIR/$LIB" \
  Transkr.cpp transcrLUSS.cpp Skiemen.cpp Kircdb.cpp fv2id.cpp ArKirciuoti.cpp Engine.cpp strtokf.cpp \
  stringWithLetterPosition.cpp TextNormalization.cpp
if [ "$OS" = Darwin ] && ! grep -q Darwin "$SRC/phonology_engine/pe_native.py"; then
  python3 - "$SRC/phonology_engine/pe_native.py" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("_supported_os = ['Windows', 'Linux']", "_supported_os = ['Windows', 'Linux', 'Darwin']")
s = s.replace("""    lib_ext = ".so"
    prefix = 'lib'
""", """    lib_ext = ".so"
    prefix = 'lib'
elif _os == "Darwin":
    folder = 'Darwin'
    lib_ext = ".dylib"
    prefix = 'lib'
""", 1)
open(p, "w").write(s)
EOF
fi
uv pip install --python "$ROOT/.venv-kirtis/bin/python" -e "$SRC"
"$ROOT/.venv-kirtis/bin/python" -c "from phonology_engine import PhonologyEngine as P; print(P().process_and_collapse('Vaikai grįžo namo.', 'utf8_stressed_word'))"
