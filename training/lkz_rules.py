#!/usr/bin/env python3
"""Settle stress from LKŽ headwords and accent classes, for sing_review.py's words.tsv.

  python training/lkz_rules.py DIR LKZ.json [--lexicon ~/.cache/kirtis/lt_morph_lexicon.sqlite] [--write]

For every words.tsv row it finds the lemma (kirtis's morphological lexicon, or the word itself
when LKŽ has it as a headword), takes the LKŽ headword and accent class (the DŽ class when the
entry gives several), and applies the paradigm rules that need no further analysis:

  class 1: the stem keeps the headword's stress in every form (kliẽrikas: kliẽrikų, kliẽrikus);
  class 2: the same, except instrumental singular and accusative plural, which stress the
           ending; when the candidates differ exactly there, the row is left alone (it needs the
           case, i.e. the sentence).

Only nouns (sm., sf., smob.) are handled, and only when every LKŽ homonym of the word is that
noun (miẽlas "chalk" (2) must not decide mieli, which is míelas "dear" (3)); verbs, adjectives and the mobile classes 3 and 4 are
listed with their LKŽ entry for review. Without --write it only reports. With --write it fills the
fix of undecided rows ("LKŽ: ..." note) and lists the rows where an existing fix (yours, an LLM's)
contradicts the rule, in lkz_conflicts.tsv, without changing them.
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sing_review as sr  # noqa: E402

ACCENTS = "̀́̃"
NOUN = re.compile(r"^\S+\s+(?:\S+\s+)?(sm\.|sf\.|smob\.|sm\.,|sf\.,)")
CLASS = re.compile(r"\((\d)\s*([ab])?\s*\)\s*([^,;(]*)")


def parse_entry(e):
    """(headword, pos, class) from an LKŽ entry: class from DŽ if given, else the first one."""
    text = e["text"]
    # entries of homonyms start with a number ("1 kùrtas sm."); LKŽ writes i with a dot above
    # before an accent (i̇̀): drop it
    head = next((w for w in text.split() if re.search(r"[^\W\d_]", w)), e["head"]).rstrip(",")
    head = unicodedata.normalize("NFC", re.sub(r"(?<=[ij])\u0307", "", unicodedata.normalize("NFD", head)))
    pos = "noun" if NOUN.match(text) else None
    classes = [(m.group(1) + (m.group(2) or ""), m.group(3)) for m in CLASS.finditer(text[:200])]
    cls = next((c for c, src in classes if re.search(r"\bDŽ", src)), classes[0][0] if classes else None)
    return head, pos, cls, classes


def stress(form):
    """(syllable index, accent mark) of an accented form."""
    marks, prev, si, mark = 0, False, None, None
    for c in unicodedata.normalize("NFD", form.lower()):
        if c in ACCENTS:
            si, mark = max(marks - 1, 0), c
        elif not unicodedata.combining(c):
            v = c in sr.ORTH_VOWELS
            marks += v and not prev
            prev = v
    return si, mark


def nsyll(form):
    return sr.stressed_index(form)[1]


def mark_at(form):
    """(plain word, index of the letter carrying the accent mark, mark)."""
    out, pos, mark = [], None, None
    for c in unicodedata.normalize("NFD", form.lower()):
        if c in ACCENTS:
            pos, mark = len(out) - 1, c
        elif unicodedata.combining(c) and out:
            out[-1] += c
        else:
            out.append(c)
    letters = [unicodedata.normalize("NFC", x) for x in out]
    return "".join(letters), pos, mark


def same_stem_stress(head, form):
    """The form has the headword's mark on the same letter of the same stem (kliẽrikas: kliẽrikų)."""
    hp, hpos, hm = mark_at(head)
    fp, fpos, fm = mark_at(form)
    return hpos is not None and hpos == fpos and hm == fm and hp[: hpos + 1] == fp[: hpos + 1]


def ending_stressed(head):
    si, n = sr.stressed_index(head)
    return si is not None and si == n - 1


# endings of instrumental singular / accusative plural, by nominative ending
STRESSED_ENDINGS = {"as": ("u", "us"), "is": ("iu", "ius"), "ys": ("iu", "ius"), "a": ("a", "as"),
                    "ė": ("e", "es"), "us": ("umi", "us"), "ias": ("iu", "ius"), "ia": ("ia", "ias")}


def class2_ambiguous(head_plain, word):
    for nom, ends in sorted(STRESSED_ENDINGS.items(), key=lambda x: -len(x[0])):
        if head_plain.endswith(nom):
            return any(word.endswith(e) for e in ends)
    return True


def strip(s):
    s = unicodedata.normalize("NFD", s)
    return unicodedata.normalize("NFC", "".join(c for c in s if c not in ACCENTS))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("lkz")
    p.add_argument("--lexicon", default=os.path.expanduser("~/.cache/kirtis/lt_morph_lexicon.sqlite"))
    p.add_argument("--metadata", help="SING metadata.csv: skip words that appear as a name "
                                       "(capitalized mid-sentence) anywhere")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    lkz = json.load(open(a.lkz, encoding="utf-8"))
    db = sqlite3.connect(a.lexicon) if os.path.exists(a.lexicon) else None
    path = os.path.join(a.dir, "words.tsv")
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))

    proper = set()
    if a.metadata:
        for _, text in sr.read_metadata(a.metadata):
            for m in sr.WORD_RE.finditer(text):
                if m.group(0)[:1].isupper() and m.start() > 0 and not re.search(r"[.!?…–—\"„“:(]\s*$", text[: m.start()]):
                    proper.add(m.group(0).lower())

    def lemmas(word):
        out = []
        if db:
            x = db.execute("select variants_json from words where word=?", (word,)).fetchone()
            if x:
                out += [v["lemma"] for v in json.loads(x[0])]
        return list(dict.fromkeys(out + [word]))

    decided, conflicts, review, stats = [], [], [], {"rule": 0, "conflict": 0, "agree": 0, "review": 0}
    for r in rows:
        word = r["word"]
        if r["homograph"] or word in proper:
            continue  # per-sentence words, and names (Kãrolis is not karõlis "bead")
        cands = {sr.norm_form(f.split("×")[0]) for f in r["kirtis"].split()}
        cands |= {sr.norm_form(f) for f in r["vdu_suggests"].split()}
        cands |= {sr.norm_form(x.split(":")[0]) for x in r["alternatives"].split()}
        entries = []
        for lem in lemmas(word):
            for e in lkz.get(lem) or []:
                head, pos, cls, classes = parse_entry(e)
                entries.append((lem, head, pos, cls, e["text"][:160]))
        if not entries:
            continue
        nouns = [x for x in entries if x[2] == "noun" and x[3] in ("1", "2")]
        heads = {sr.norm_form(x[1]) for x in nouns}
        rule_form = None
        # every LKŽ homonym must be that noun: 1 miẽlas sm. (2) "chalk" is not 2 míelas adj. (3) "dear"
        if nouns and len(nouns) == len(entries) and len(heads) == 1 and len({x[3] for x in nouns}) == 1:
            lem, head, pos, cls, text = nouns[0]
            if cls == "2" and (ending_stressed(head) or class2_ambiguous(strip(head).lower(), word)):
                rule_form = None  # rankà: the stem stress differs from the headword's; or case-dependent
            else:
                fits = [c for c in cands if same_stem_stress(head, c) and nsyll(c) == nsyll(word)]
                if len(fits) == 1:
                    rule_form = fits[0]
        info = "; ".join(f"{h} ({c or '?'})" for _, h, _, c, _ in entries)
        if rule_form is None:
            if int(r["tier"]) <= 8 and not r["fix"].strip():
                review.append((r["tier"], word, r["kirtis"], r["vdu_suggests"], info, entries[0][4]))
                stats["review"] += 1
            continue
        why = f"LKŽ: {nouns[0][1]} ({nouns[0][3]}), stem stress kept"
        fix = r["fix"].strip()
        if fix and fix.lower() != "ok":
            if sr.norm_form(fix) == rule_form:
                stats["agree"] += 1
            else:
                conflicts.append((word, r["kirtis"], fix, r["note"], rule_form, why))
                stats["conflict"] += 1
        elif fix.lower() == "ok":
            if rule_form in {sr.norm_form(f.split("×")[0]) for f in r["kirtis"].split()} and len(r["kirtis"].split()) == 1:
                stats["agree"] += 1
            else:
                conflicts.append((word, r["kirtis"], fix, r["note"], rule_form, why))
                stats["conflict"] += 1
        elif int(r["tier"]) <= 8 or rule_form != sr.norm_form(r["kirtis"].split("×")[0]):
            r["fix"], r["note"] = rule_form, why
            decided.append((word, r["kirtis"], rule_form, why))
            stats["rule"] += 1

    print(f"settled by rule: {stats['rule']}, existing fixes that agree: {stats['agree']}, "
          f"that contradict: {stats['conflict']}, in LKŽ but needing review: {stats['review']}")
    for x in conflicts:
        print("  conflict:", " | ".join(x))
    sr.write_tsv(os.path.join(a.dir, "lkz_review.tsv"), ["tier", "word", "kirtis", "vdu", "lkz", "entry"], review)
    sr.write_tsv(os.path.join(a.dir, "lkz_conflicts.tsv"),
                 ["word", "kirtis", "fix", "note", "lkz_rule", "why"], conflicts)
    if a.write:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
        print(f"wrote {path}")
    else:
        for x in decided[:30]:
            print("  would set:", " | ".join(x))


if __name__ == "__main__":
    main()
