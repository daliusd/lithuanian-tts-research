#!/usr/bin/env python3
"""Fill words.tsv fixes from derivation rules for names, or from a proposals file, checked by ear.

  python training/name_rules.py METADATA DIR [--proposals P.json] [--write]

Rules (Lithuanian surnames, as VLKK describes them):
  unmarried women  -áitė, -ýtė, -ū́tė, -ùtė: the suffix is always stressed (Petrauskáitė, Jadzýtė);
  married women    -ienė keeps the husband's stress when his surname is class 1 or 2; the suffix
                   types handled here are always so: -iñskienė, -aũskienė, -ãvičienė, -ẽvičienė, -áitienė;
                   a stressed -ienė suffix is always acute: -íenė (kirtis sometimes writes -iẽnė);
  men              -iñskas, -aũskas are class 2 (ending stressed in instrumental sg. -ù and
                   accusative pl. -ùs); -ãvičius, -ẽvičius class 1; -áitis class 1.
A proposals file adds forms from elsewhere (e.g. an LLM pass over foreign names, which keep the
stress of their source language: Vancouver -> Vankùveris): {"word": ["form", "why"], ...}.

Every proposed form is checked against the recordings (DIR/audio.json from sing_review.py build
--prosody): when the speaker's stress, averaged over the word's occurrences, is on another
syllable by log-odds >= 3, the row is not filled but listed in rule_conflicts.tsv. Rows that
already have a fix are never changed. Without --write it only reports.
"""
import argparse
import collections
import csv
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sing_review as sr  # noqa: E402

ACUTE, GRAVE, CIRC = "́", "̀", "̃"
CASE_END = r"(ė|ės|ei|ę|e|ėje|ių|ėms|ėmis|ėse)"


def plain(s):
    s = unicodedata.normalize("NFD", s.lower())
    return unicodedata.normalize("NFC", "".join(c for c in s if c not in (ACUTE, GRAVE, CIRC)))


def put(word, pos, mark):
    """Word with an accent mark after the character at index pos (of the NFC plain word)."""
    w = plain(word)
    return unicodedata.normalize("NFC", w[: pos + 1] + mark + w[pos + 1:])


def rule(word):
    w = plain(word)
    m = re.search(r"(ait|(?<![aeiouyąęėįųū])(?:yt|ūt|ut))" + CASE_END + "$", w)
    if m and not re.search(r"ien" + CASE_END + "$", w):
        s = m.start()
        if m.group(1) == "ait":
            return put(w, s, ACUTE), "unmarried woman's surname: -áitė is stressed"
        mark = {"yt": ACUTE, "ūt": ACUTE, "ut": GRAVE}[m.group(1)]
        return put(w, s, mark), f"unmarried woman's surname: -{m.group(1)}ė is stressed"
    m = re.search(r"(insk|ausk|avič|evič|ait)ien" + CASE_END + "$", w)
    if m:
        s, suf = m.start(), m.group(1)
        form = {"insk": put(w, s + 1, CIRC), "ausk": put(w, s + 1, CIRC), "avič": put(w, s, CIRC),
                "evič": put(w, s, CIRC), "ait": put(w, s, ACUTE)}[suf]
        return form, f"married woman's surname from -{suf}-: the husband's stem stress is kept (class 1/2)"
    m = re.search(r"(insk|ausk)(as|o|ui|ą|u|e|ai|ų|ams|us|uose|ais)$", w)
    if m:
        s, end = m.start(), m.group(2)
        if end in ("u", "us"):  # instrumental sg. / accusative pl. of class 2: ending stressed
            return put(w, len(w) - len(end), GRAVE), f"-{m.group(1)}as is class 2: -{end} stressed"
        return put(w, s + 1, CIRC), f"-{m.group(1)}as is class 2: stem -{m.group(1)}- stressed"
    m = re.search(r"(avič|evič)(ius|iaus|iui|ių|iumi|iuje|iai|iams|ius|iais)$", w)
    if m:
        return put(w, m.start(), CIRC), f"-{m.group(1)}ius is class 1: stem stress kept"
    return None


def occurrences(meta):
    """word -> [(sentence id, word index)], word index as in audio.json; and the words that are
    capitalized wherever they occur (names: the surname rules apply only to them)."""
    out = collections.defaultdict(list)
    lower = set()
    for uid, text in meta:
        for n, m in enumerate(sr.WORD_RE.finditer(text)):
            out[m.group(0).lower()].append((uid, n))
            if not m.group(0)[:1].isupper():
                lower.add(m.group(0).lower())
    return out, set(out) - lower


def audio_objection(form, occ, audio):
    """(margin, syllable the speaker preferred) if the recordings clearly stress another syllable."""
    si, n = sr.stressed_index(form)
    if si is None:
        return None
    tot, k = [0.0] * n, 0
    for uid, i in occ:
        x = audio.get(uid, {}).get(str(i))
        if x and len(x["lp"]) == n:
            tot = [a + b for a, b in zip(tot, x["lp"])]
            k += 1
    if not k:
        return None
    best = max(range(n), key=lambda j: tot[j])
    margin = (tot[best] - tot[si]) / k
    return (margin, best) if best != si and margin >= 3 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metadata")
    p.add_argument("dir")
    p.add_argument("--proposals")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    meta = sr.read_metadata(a.metadata)
    occ, names = occurrences(meta)
    audio = json.load(open(os.path.join(a.dir, "audio.json"), encoding="utf-8"))
    proposals = json.load(open(a.proposals, encoding="utf-8")) if a.proposals else {}
    path = os.path.join(a.dir, "words.tsv")
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
    filled, conflicts, same = [], [], 0
    for r in rows:
        if r["fix"].strip() or r["homograph"]:
            continue
        prop = proposals.get(r["word"])
        got = (prop[0], "LLM: " + prop[1]) if prop else None
        if got is None and r["word"] in names:
            rr = rule(r["word"])
            got = (rr[0], "rule: " + rr[1]) if rr else None
        suffix = r"iẽn(?=(ė|ės|ei|ę|e|ėje|ių|ėms|ėmis|ėse)$)"
        if got is None and r["word"] in names and len(r["kirtis"].split()) == 1 and re.search(suffix, r["kirtis"]):
            # a stressed -ienė suffix is always acute: Tuomíenė, never Tuomiẽnė
            got = (re.sub(suffix, "íen", r["kirtis"]), "rule: stressed -ienė is acute (-íenė)")
        if got is None:
            continue
        form, why = got
        if sr.norm_form(form) == sr.norm_form(r["kirtis"]):
            same += 1  # kirtis already wrote it
            r["fix"], r["note"] = "ok", why
            filled.append((r["word"], r["kirtis"], "ok", why))
            continue
        obj = audio_objection(form, occ.get(r["word"], []), audio)
        if obj:
            conflicts.append((r["word"], r["kirtis"], r["vdu_suggests"], form, why,
                              f"speaker stresses syllable {obj[1] + 1} by {obj[0]:+.1f}", r["example"]))
            continue
        r["fix"], r["note"] = form, why
        filled.append((r["word"], r["kirtis"], form, why))
    print(f"filled {len(filled)} rows ({same} confirm kirtis), {len(conflicts)} left because the recording disagrees")
    for x in filled[:25]:
        print("  ", " | ".join(x))
    sr.write_tsv(os.path.join(a.dir, "rule_conflicts.tsv"),
                 ["word", "kirtis", "vdu", "proposed", "why", "recording", "example"], conflicts)
    if a.write:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
