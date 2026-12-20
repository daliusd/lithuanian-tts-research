#!/bin/bash
# Build the LIEPA synthesizer (Vilnius University, BSD-2) on macOS or Linux.
#   bash synthesis/liepa/build.sh /path/to/laba-diena-tts
# Sources: https://github.com/aleksas/laba-diena-tts (native-modules/)
# Voices:  https://rastija.lt/liepa_atnaujinimai/SintezesVariklis_LIEPAprojektas.zip (1.8 GB, folder programos/)
set -euo pipefail
SRC=${1:?path to laba-diena-tts}/native-modules
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$HERE/lib; mkdir -p "$OUT"
F="-O2 -w -fPIC -std=c++11 -I$HERE/shim -I$SRC/include"
EXT=so; SHARED=-shared; NAME=-Wl,-soname,
if [ "$(uname)" = Darwin ]; then EXT=dylib; SHARED=-dynamiclib; NAME=-Wl,-install_name,@rpath/; fi
for m in RateChange TextNormalization transcrLUSS UnitSelection; do
  c++ $F $SHARED ${NAME}lib$m.$EXT -o "$OUT/lib$m.$EXT" "$SRC"/$m/*.cpp
done
c++ $F $SHARED ${NAME}libLithUSS.$EXT -o "$OUT/libLithUSS.$EXT" "$SRC"/LithUSS/*.cpp -L"$OUT" -lRateChange -lTextNormalization -ltranscrLUSS -lUnitSelection
c++ $F -I"$SRC/LithUSS" -o "$HERE/liepa_say" "$HERE/liepa_say.cpp" -L"$OUT" -lLithUSS -Wl,-rpath,"$OUT"
echo "built $HERE/liepa_say"
