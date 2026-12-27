#!/usr/bin/env python3
"""List stress homograph candidates that find_homographs.py misses, using LIEPA's stress engine.

  .venv-kirtis/bin/python lexicon/find_liepa_homographs.py OUT.tsv [--min-count 2]

find_homographs.py only knows words that have a Wiktionary table. Liepa has a wider dictionary: this
script runs every word of kirtis's lexicon through it and keeps the words for which Liepa gives two
stressed forms with the same grammatical reading, so that only the meaning can choose. (For verbs
Liepa names no person or tense, so there the two forms may also differ in grammar.)

The output is a list of candidates, not evidence, and most of it is not homographs:
  - free variants (auksìnė / áuksinė)
  - Liepa's own inflection of adjectives, participles and nouns (kampų̃ / kámpų)
Check both headwords and accent classes in LKŽ, and the exact forms in VDU Kirčiuoklis. Checked
words go into homographs-extra.tsv. Neuter / feminine participle endings (-ta, -ma, -tos, ...) are
skipped, because their two forms always differ in grammar.
"""

import argparse
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "synthesis"))
from accent import Liepa, nfc  # noqa: E402

VERB_RULE = "taisytina"  # Liepa's fallback "verb stem and ending" rule: no person or tense
PARTICIPLE = re.compile(r"(ta|ma|tos|mos|tosios|mosios)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--lexicon", default=os.path.expanduser("~/.cache/kirtis/lt_morph_lexicon.sqlite"))
    ap.add_argument("--min-count", type=int, default=2)
    a = ap.parse_args()

    listed = set()
    for name in ("homographs.tsv", "homographs-extra.tsv"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            listed |= {line.split("\t", 1)[0] for line in open(path, encoding="utf-8")}

    rows = sqlite3.connect(a.lexicon).execute(
        "SELECT word, total_count, variants_json FROM words WHERE total_count >= ? ORDER BY total_count DESC, word",
        (a.min_count,)).fetchall()
    rows = [r for r in rows if r[0].isalpha() and len(r[0]) > 2]
    liepa, n = Liepa(), 0
    with open(a.out, "w", encoding="utf-8") as out:
        out.write("word\tcount\tkind\tforms\treading\tkirtis_knows\tlisted\n")
        for i in range(0, len(rows), 40):
            chunk = rows[i:i + 40]
            details = {}
            for d in liepa.words(". ".join(r[0] for r in chunk) + "."):
                details.setdefault(d["word"].lower(), d)
            for word, count, variants in chunk:
                if word not in details:
                    continue
                by_reading = {}
                for form, reading, _ in Liepa.candidates(word, details[word]):
                    if reading != "UNKNOWN":
                        by_reading.setdefault(reading, []).append(form)
                for reading, forms in by_reading.items():
                    verb = VERB_RULE in reading
                    if len(forms) < 2 or verb and PARTICIPLE.search(word):
                        continue
                    knows = ", ".join(f"{nfc(v['form'])}:{v['count']}" for v in json.loads(variants))
                    out.write("\t".join([word, str(count), "verb" if verb else "nominal", " / ".join(forms),
                                         "" if verb else reading, knows, "yes" if word in listed else ""]) + "\n")
                    n += 1
    print(f"{n} candidates", file=sys.stderr)


if __name__ == "__main__":
    main()
