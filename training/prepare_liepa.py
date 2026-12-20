"""Prepare the LIEPA TTS corpus (meldynamics/liepa-tts, CC BY 4.0) for Piper training.

Writes  OUT/wavs/*.wav  and  OUT/metadata.csv  in Piper's "custom phonemes" format
(--data.phoneme_type text): each line is  file.wav|IPA  or, for several speakers,
file.wav|speaker|IPA.

The IPA comes from the corpus's stress-marked text (text_stressed_unicode_a): every
marked word gets exactly that pitch accent, unmarked words fall back to Piper's
Lithuanian stress dictionary. This is the same phonemizer used at synthesis time by
synthesis/piper_accented.py, so a voice trained on this data obeys stress marks
written in the input text.

usage:
  python prepare_liepa.py --speakers Edvardas --out data/edvardas
  python prepare_liepa.py --speakers Aiste Edvardas Regina Vladas --out data/all
  python prepare_liepa.py --speakers Edvardas --split test --limit 20 --out /tmp/check

Speakers: Aiste, Edvardas, Regina, Vladas (about 3-3.6 h each, 22.05 kHz).
"""
import argparse
import sys
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "synthesis"))
from piper_accented import AccentAwarePhonemizer  # noqa: E402

REPO = "meldynamics/liepa-tts"
COLUMNS = ["audio", "filepath", "filename", "text_stressed_unicode_a", "transcription"]


def speaker_of(filepath: str) -> str:
    for name in ("Aiste", "Edvardas", "Regina", "Vladas"):
        if name.lower() in filepath.lower():
            return name
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])
    ap.add_argument("--limit", type=int, default=0, help="stop after N clips (for testing)")
    ap.add_argument("--plain", action="store_true",
                    help="ignore the corpus stress marks (dictionary stress only)")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    wanted = {s.lower() for s in a.speakers}
    multi = len(wanted) > 1
    ph = AccentAwarePhonemizer()

    files = sorted(f for f in list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("data/") and f.endswith(".parquet")
                   and (a.split == "all" or f"/{a.split}-" in f))
    n, skipped = 0, 0
    with open(out / "metadata.csv", "w", encoding="utf-8") as meta:
        for f in files:
            path = hf_hub_download(REPO, f, repo_type="dataset")
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=64, columns=COLUMNS):
                for row in batch.to_pylist():
                    spk = speaker_of(row["filepath"])
                    if spk.lower() not in wanted:
                        continue
                    text = row["transcription"] if a.plain else row["text_stressed_unicode_a"]
                    text = unicodedata.normalize("NFC", (text or "").strip())
                    if not text:
                        skipped += 1
                        continue
                    ipa = ph.phonemize_sentence(text)
                    wav_name = f"{spk.lower()}_{Path(row['filename']).stem}.wav"
                    (out / "wavs" / wav_name).write_bytes(row["audio"]["bytes"])
                    meta.write(f"{wav_name}|{spk}|{ipa}\n" if multi else f"{wav_name}|{ipa}\n")
                    n += 1
                    if a.limit and n >= a.limit:
                        break
                if a.limit and n >= a.limit:
                    break
            if a.limit and n >= a.limit:
                break
    print(f"wrote {n} clips to {out} ({skipped} skipped, multi-speaker={multi})")


if __name__ == "__main__":
    main()
