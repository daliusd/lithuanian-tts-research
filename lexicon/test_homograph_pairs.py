#!/usr/bin/env python3
"""Run kirtis on stress homograph minimal pairs and report which side it gets wrong.

  .venv-kirtis/bin/python lexicon/test_homograph_pairs.py [lexicon/homograph_pairs.json] \
      [--tsv lexicon/homographs.tsv] [--user-lexicon]

Before running, every expected form is checked against the Wiktionary cells of its spelling in
--tsv (from find_homographs.py) or the dictionary-checked forms in homographs-extra.tsv, so a pair
cannot carry a stress form that was not in a source.
kirtis runs without our lt-stress-fixes.json unless --user-lexicon is given: the point is to
measure kirtis itself.
"""

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from find_homographs import norm, plain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="?", default=os.path.join(HERE, "homograph_pairs.json"))
    ap.add_argument("--tsv", default=os.path.join(HERE, "homographs.tsv"))
    ap.add_argument("--user-lexicon", action="store_true")
    a = ap.parse_args()

    cells = {r["word"]: r["forms"] for r in csv.DictReader(open(a.tsv, encoding="utf-8"), delimiter="\t")}
    for r in csv.DictReader(open(os.path.join(HERE, "homographs-extra.tsv"), encoding="utf-8"), delimiter="\t"):
        cells[r["word"]] = cells.get(r["word"], "") + " ; " + norm(r["forms"])
    pairs = json.load(open(a.pairs, encoding="utf-8"))["minimal_pairs"]
    for p in pairs:
        for e in p["expected_a"] + p["expected_b"]:
            if norm(e).lower() not in cells.get(p["word"], ""):
                sys.exit(f"{p['pair_id']}: {e} is not a sourced form of {p['word']}: {cells.get(p['word'])}")

    from kirtis.engine import KirtisEngine
    lex = os.path.join(HERE, "lt-stress-fixes.json") if a.user_lexicon else None
    eng = KirtisEngine(mode="ensemble", user_lexicon=lex)

    ok = total = 0
    for p in pairs:
        for side in "ab":
            sent, expected = p[f"sent_{side}"], [norm(e).lower() for e in p[f"expected_{side}"]]
            toks = [t for t in eng.accentuate(sent).to_dict()["tokens"] if plain(t["word"]) == p["word"]]
            got = norm(toks[0]["kirtis"]).lower() if toks else "?"
            good = got in expected
            ok += good
            total += 1
            info = f"({toks[0]['source']}, {toks[0]['confidence']})" if toks else ""
            print(f"{'OK  ' if good else 'FAIL'} {p['category']:13} {p['word']:10} expected {expected[0]:10} "
                  f"got {got:10} {info} | {sent}")
    print(f"{ok}/{total} correct")


if __name__ == "__main__":
    main()
