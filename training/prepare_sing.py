"""Prepare one SING speaker (CLARIN-LT) for Piper training.

Writes  OUT/wavs/*.wav  and  OUT/metadata.csv  in Piper's "custom phonemes" format
(--data.phoneme_type text, line = file.wav|IPA), plus OUT/holdout.csv: sentences kept
out of training to listen to after each checkpoint.

Input is the reviewed stress-marked text from training/sing_review.py apply
(accented.reviewed.tsv: id, plain, accented) and the 22.05 kHz wavs. Stress marks
become IPA through the same phonemizer used at synthesis time
(synthesis/piper_accented.py), so the voice obeys marks written in its input.

With --textgrids, each clip is trimmed to the speech found by SING's alignment plus
--pad seconds on both sides (SING clips start and end with ~0.4 s of silence).

usage (needs piper-tts >= 1.9 and soundfile):
  python training/prepare_sing.py data/sing/sau/accented.reviewed.tsv data/sing/sau/wavs \
      --textgrids SING/sau --out data/sau
  python training/prepare_sing.py ... --limit 20 --out /tmp/check

SING's licence (NewGenLTU OpenRAIL-D) needs the speaker's prior informed consent to
synthesize their voice and disclosure that output is synthetic: see training/README.md.
"""
import argparse
import csv
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "synthesis"))
from piper_accented import AccentAwarePhonemizer, ortho_accent  # noqa: E402

WORD = re.compile(r"[^\W\d_]+(?:[\u0300-\u036f]*[^\W\d_]*)*")


def speech_span(textgrid):
    """(start, end) of the first and last labelled phone in SING's alignment."""
    tg = open(textgrid, encoding="utf-8").read()
    tier = re.split(r'"IntervalTier"\n', tg)[1]
    phones = [(float(a), float(b)) for a, b, x in re.findall(r'\n([\d.]+)\n([\d.]+)\n"(.*)"', tier)
              if x.strip()]
    return (phones[0][0], phones[-1][1]) if phones else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", help="accented.reviewed.tsv (id, plain, accented)")
    ap.add_argument("wavs", help="folder of ID.wav at 22.05 kHz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--textgrids", help="folder of ID.TextGrid: trim leading/trailing silence")
    ap.add_argument("--pad", type=float, default=0.15, help="silence kept around speech (s)")
    ap.add_argument("--max-seconds", type=float, default=20.0, help="drop longer clips")
    ap.add_argument("--holdout", type=int, default=50, help="sentences kept out of training")
    ap.add_argument("--limit", type=int, default=0, help="stop after N clips (for testing)")
    ap.add_argument("--keep-holdout", help="an earlier holdout.csv: hold out the same sentences, so a run "
                                           "that continues never trains on them (default: pick --holdout at random)")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    allowed = set(json.load(open(HERE / "lt_phoneme_id_map.json", encoding="utf-8")))
    ph = AccentAwarePhonemizer()

    rows = list(csv.DictReader(open(a.text, encoding="utf-8"), delimiter="\t"))
    random.Random(0).shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    held = {r["id"] for r in rows[: a.holdout]}
    if a.keep_holdout:
        held = {line.split("|")[0] for line in open(a.keep_holdout, encoding="utf-8") if line.strip()}

    stats = dict(clips=0, seconds=0.0, too_long=0, no_audio=0, unmarked=0, words=0)
    bad_symbols, unmarked = {}, {}
    with open(out / "metadata.csv", "w", encoding="utf-8") as meta, \
            open(out / "holdout.csv", "w", encoding="utf-8") as hold:
        for r in rows:
            wav = Path(a.wavs) / f"{r['id']}.wav"
            if not wav.exists():
                stats["no_audio"] += 1
                continue
            audio, sr = sf.read(wav, dtype="int16")
            assert sr == 22050, f"{wav}: {sr} Hz"
            if a.textgrids:
                span = speech_span(Path(a.textgrids) / f"{r['id']}.TextGrid")
                if span:
                    s, e = max(0, int((span[0] - a.pad) * sr)), int((span[1] + a.pad) * sr)
                    audio = audio[s:e]
            seconds = len(audio) / sr
            if seconds > a.max_seconds:
                stats["too_long"] += 1
                continue

            text = unicodedata.normalize("NFC", r["accented"].strip())
            for w in WORD.findall(text):
                plain, found, groups = ortho_accent(w)
                stats["words"] += 1
                if found is None and groups > 1:  # left to Piper's stress dictionary
                    stats["unmarked"] += 1
                    unmarked[plain.lower()] = unmarked.get(plain.lower(), 0) + 1
            ipa = ph.phonemize_sentence(text)
            for c in set(ipa) - allowed:
                bad_symbols[c] = bad_symbols.get(c, 0) + 1

            if r["id"] in held:
                hold.write(f"{r['id']}|{r['plain']}|{text}\n")
                continue
            sf.write(out / "wavs" / wav.name, audio, sr, subtype="PCM_16")
            meta.write(f"{wav.name}|{ipa}\n")
            stats["clips"] += 1
            stats["seconds"] += seconds

    print(f"wrote {stats['clips']} clips, {stats['seconds'] / 3600:.2f} h, to {out}; "
          f"{len(held)} held out, {stats['too_long']} longer than {a.max_seconds:g} s dropped, "
          f"{stats['no_audio']} without audio")
    print(f"{stats['unmarked']} of {stats['words']} words of 2+ syllables had no stress mark "
          f"(Piper's dictionary decides); most frequent: "
          + ", ".join(f"{w}×{n}" for w, n in sorted(unmarked.items(), key=lambda x: -x[1])[:15]))
    if bad_symbols:
        print("IPA symbols missing from lt_phoneme_id_map.json (Piper drops them):",
              ", ".join(f"{c!r} U+{ord(c):04X} ×{n}" for c, n in sorted(bad_symbols.items(), key=lambda x: -x[1])))
    else:
        print("every IPA symbol is in lt_phoneme_id_map.json")


if __name__ == "__main__":
    main()
