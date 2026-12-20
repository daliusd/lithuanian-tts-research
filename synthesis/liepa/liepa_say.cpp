// Minimal LIEPA driver: liepa_say <voiceDir/> <cp1257-text-file> <out.wav> [speed] [pitch]
// Run from the voices folder (programos/), e.g. liepa_say ./Regina/ text.cp1257.txt out.wav
// Text must be Windows-1257: iconv -f UTF-8 -t CP1257 in.txt > text.cp1257.txt
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "LithUSS.h"
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage\n"); return 1; }
  int speed = argc > 4 ? atoi(argv[4]) : 100, pitch = argc > 5 ? atoi(argv[5]) : 100;
  if (!loadLUSS()) { fprintf(stderr, "loadLUSS failed\n"); return 2; }
  int r = initLUSS("", argv[1]);
  if (r) { fprintf(stderr, "init: %s\n", getLUSSErrorMessages(r)); return 3; }
  FILE* f = fopen(argv[2], "rb"); if (!f) return 4;
  std::vector<short> out; char line[8192];
  std::vector<short> gap(22050 * 35 / 100, 0);
  while (fgets(line, sizeof line, f)) {
    size_t n = strlen(line); while (n && (line[n-1]=='\n'||line[n-1]=='\r')) line[--n] = 0;
    if (!n) continue;
    int len = n < 1600 ? 1600 : (int)n;
    unsigned int bufsize = len * 1250 * (speed >= 100 ? speed : speed * 100 / 150) / 100;
    std::vector<short> buf(bufsize, 0); int evsz = len; std::vector<event> ev(evsz);
    r = synthesizeWholeText(line, buf.data(), &bufsize, ev.data(), &evsz, speed, pitch);
    if (r) { fprintf(stderr, "synth: %s\n", getLUSSErrorMessages(r < 0 ? -r : r)); return 5; }
    out.insert(out.end(), buf.begin(), buf.begin() + bufsize);
    out.insert(out.end(), gap.begin(), gap.end());
  }
  raw2wav((int)out.size(), argv[3], out.data());
  printf("ok %zu samples\n", out.size());
  unloadLUSS(); return 0;
}
