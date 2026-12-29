#!/usr/bin/env python3
"""Find Lithuanian stress homographs: one spelling, different stress, different reading.

  python3 -I lexicon/find_homographs.py WIKTIONARY.jsonl OUT.tsv \
      [--lexicon ~/.cache/kirtis/lt_morph_lexicon.sqlite] [--kirtis ~/projects/kirtis]

WIKTIONARY.jsonl is kaikki.org's extract of the English Wiktionary's Lithuanian entries
(https://kaikki.org/dictionary/Lithuanian/kaikki.org-dictionary-Lithuanian.jsonl). Every stressed
form of every inflection table goes in, with the cell it fills (lemma, part of speech, tags).
Forms are grouped by their plain spelling. A spelling is a homograph when two stress forms each
have a reading the other lacks. Forms that share a reading are free variants (rañką / rankà) and
are not listed.

Each row gets a type:
  paradigm  one lemma, different cells (galvõs gen. sg. / gálvos nom. pl.): the case or tense
            settles it, so a morphological tagger can resolve it
  pos       different lemmas of different parts of speech (kalbà noun / kal̃ba verb)
  lexical   different lemmas of the same part of speech (sū́ris cheese / sū̃ris saltiness): only
            the meaning settles it
and a "tone" flag when the forms differ only in the accent mark on the same syllable.

With --lexicon, each row shows the word's corpus count and the forms kirtis's lexicon knows (the
count is for ranking only, never evidence). With --kirtis, rows that kirtis's HOMOGRAPH_PARADIGMS
covers are marked, and its curated forms that Wiktionary does not show are listed to stderr.
Wiktionary's text is CC BY-SA; quote it as such.
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import unicodedata
from collections import defaultdict

MARKS = {"\u0301", "\u0300", "\u0303"}  # acute, grave, circumflex (tilde)
SKIP_TAGS = {"table-tags", "inflection-template", "romanization"}
# tags that name no cell of their own: "positive" degree is the default, and Wiktionary tags the
# same neuter cell "neuter" in the head line and "neuter positive" in the table
DROP_TAGS = {"error-unrecognized-form", "canonical", "positive"}
HEAD_TAGS = {"masculine", "feminine", "singular", "plural"}


def norm(s):
    # Wiktionary writes a combining dot above on a stressed i (i̇̃); kirtis does not. Only that dot
    # goes: in NFD, ė is also e + U+0307, and it must stay.
    out, base = [], ""
    for c in unicodedata.normalize("NFD", s):
        if not unicodedata.combining(c):
            base = c
        elif c == "\u0307" and base in "iI":
            continue
        out.append(c)
    return unicodedata.normalize("NFC", "".join(out))


def plain(s):
    return unicodedata.normalize(
        "NFC", "".join(c for c in unicodedata.normalize("NFD", s) if c not in MARKS)).lower()


def stressed(s):
    return any(c in MARKS for c in unicodedata.normalize("NFD", s))


def syllable_of_mark(s):
    """(index of the stressed letter in the plain word, mark) or None."""
    d = unicodedata.normalize("NFD", s.lower())
    i = -1
    for c in d:
        if unicodedata.combining(c):
            if c in MARKS:
                return i, c
        else:
            i += 1
    return None


VOWELS = set("aąeęėiįyouųū")


def stress_nucleus(s):
    """Index of the first letter of the stressed syllable's nucleus, so tone-only differences
    (gálvos / gal̃vos, mark on a vs l) count as one position."""
    pos = syllable_of_mark(s)
    if not pos:
        return None
    p = plain(s)
    i = pos[0]
    while i > 0 and p[i] not in VOWELS:
        i -= 1
    while i > 0 and p[i - 1] in VOWELS and p[i - 1:i + 1] not in ("ia", "io", "iu", "ią", "ių", "ie"):
        i -= 1
    return i


LONG = set("ąęėįyoųū")


def fix_future(form, lemma, pos):
    """The extract still has naudós, važiúos, gáus for the 3rd person future. An acute on the last
    syllable becomes a circumflex there (naudõs, važiuõs, gaũs), as Wiktionary's own pages now show.
    In a diphthong the circumflex goes on the second letter. The grave of ìr, ìn, ùl ... is the same
    acute, so virti has vir̃s, like virsti (VDU Kirčiuoklis); a short vowel keeps its grave (bùs)."""
    if pos != "verb" or not lemma.endswith("ti") or plain(form) != lemma[:-2] + "s":
        return form
    pos_mark = syllable_of_mark(form)
    if not pos_mark:
        return form
    p, i = plain(form), pos_mark[0]
    mixed = pos_mark[1] == "\u0300" and p[i] in "iu" and p[i + 1] in "lmnr"
    if pos_mark[1] != "\u0301" and not mixed:
        return form
    # last letter of the stressed nucleus (the extract also has kaúks, already marked on the second)
    end = i + 1 if p[i] not in LONG and p[i + 1] in "eoiulmnr" else i
    if any(c in VOWELS for c in p[end + 1:]):
        return form  # not the last syllable
    return norm(p[:end + 1] + "\u0303" + p[end + 1:])


# Forms the extract has in the wrong accent class. Wiktionary's own page now has the right one:
# morkà is class 2 there and in LKŽ, the extract has it in class 4.
FIXED_FORMS = {
    "morka": {"morkõs": "mõrkos", "morkų̃": "mõrkų", "morkóms": "mõrkoms", "morkomìs": "mõrkomis",
              "morkojè": "mõrkoje", "morkosè": "mõrkose"},
}


def readings(path):
    """Yield (stressed form, lemma, pos, tags, gloss)."""
    for line in open(path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("lang_code") != "lt":
            continue
        lemma, pos = e["word"], e.get("pos", "")
        senses = e.get("senses") or []
        gloss = "; ".join(g for s in senses[:2] for g in (s.get("glosses") or [])[:1])[:80]
        form_of = [f.get("word") for s in senses for f in (s.get("form_of") or [])]
        if form_of and all(form_of):
            # a "form of" page: its forms belong to the lemma's own table, which we read there
            continue
        for f in e.get("forms") or []:
            form = fix_future(norm(f.get("form", "")), lemma, e.get("pos", ""))
            form = FIXED_FORMS.get(lemma, {}).get(form, form)
            raw = set(f.get("tags") or [])
            if not form or " " in form or not stressed(form) or raw & SKIP_TAGS:
                continue
            tags = {t for t in raw if t not in DROP_TAGS and not t.startswith("stress-pattern")}
            if "error-unrecognized-form" in raw:
                # a table cell whose tags were lost or partly lost: the form itself stands for the
                # reading, so it is never taken for a free variant of another cell
                tags.add("cell=" + form.lower())
            elif "canonical" not in raw and tags <= HEAD_TAGS:
                continue  # a head-line form ("galvos" plural), not a table cell
            yield form, lemma, pos, tuple(sorted(tags)), gloss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("out")
    ap.add_argument("--lexicon", default=os.path.expanduser("~/.cache/kirtis/lt_morph_lexicon.sqlite"))
    ap.add_argument("--kirtis", default=os.path.expanduser("~/projects/kirtis"))
    a = ap.parse_args()

    by_plain = defaultdict(lambda: defaultdict(set))  # plain -> form -> {(lemma, pos, tags)}
    gloss_of = {}
    for form, lemma, pos, tags, gloss in readings(a.jsonl):
        by_plain[plain(form)][form.lower()].add((lemma, pos, tags))
        gloss_of[(lemma, pos)] = gloss

    curated = {}
    if a.kirtis and os.path.isdir(a.kirtis):
        sys.path.insert(0, os.path.join(a.kirtis, "src"))
        try:
            from kirtis.morphology import HOMOGRAPH_PARADIGMS
            curated = {k: [c.form for c in v] for k, v in HOMOGRAPH_PARADIGMS.items()}
        except Exception as e:  # kirtis needs its own venv for some imports
            print(f"kirtis: {e}", file=sys.stderr)

    db = sqlite3.connect(a.lexicon) if a.lexicon and os.path.exists(a.lexicon) else None

    def lex(word):
        if not db:
            return 0, []
        r = db.execute("SELECT total_count, variants_json FROM words WHERE word = ?", (word,)).fetchone()
        if not r:
            return 0, []
        return r[0], [(norm(v["form"]).lower(), v.get("count", 0)) for v in json.loads(r[1])]

    rows = []
    for p, forms in by_plain.items():
        if len(forms) < 2:
            continue
        # drop forms whose every reading another form also has (free variants)
        distinct = {f: rs for f, rs in forms.items()
                    if any(r not in set().union(*(o for g, o in forms.items() if g != f)) for r in rs)}
        if len(distinct) < 2:
            continue
        # one stressed syllable per spelling, else tone-only
        nuclei = {stress_nucleus(f) for f in distinct}
        lemmas = {(r[0], r[1]) for rs in distinct.values() for r in rs}
        # readings each form has exclusively
        excl = {f: [r for r in rs if not any(r in o for g, o in distinct.items() if g != f)]
                for f, rs in distinct.items()}
        lemma_sets = [{(r[0], r[1]) for r in rs} for rs in excl.values()]
        if all(ls == lemma_sets[0] for ls in lemma_sets) and len(lemma_sets[0]) == 1:
            kind = "paradigm"
        elif len({r[1] for ls in lemma_sets for r in ls}) > 1 and not set.intersection(*[{r[1] for r in ls} for ls in lemma_sets]):
            kind = "pos"
        elif any(ls & lemma_sets[0] for ls in lemma_sets[1:]):
            kind = "paradigm"  # one lemma shared, plus others
        else:
            kind = "lexical"
        minor = all(all("vocative" in r[2] for r in rs) for f, rs in excl.items()
                    if rs and f != max(excl, key=lambda g: len(excl[g])))
        count, known = lex(p)
        known_forms = {f for f, _ in known}
        cell = []
        for f, rs in sorted(excl.items()):
            desc = sorted({f"{r[0]}/{r[1]}:{'.'.join(t[:3] for t in r[2]) or '-'}" for r in rs})
            cell.append(f"{f} [{', '.join(desc[:4])}{', …' if len(desc) > 4 else ''}]")
        glosses = " | ".join(f"{l}: {gloss_of.get((l, pp), '')}" for l, pp in sorted(lemmas))[:200]
        missing = sorted(f for f in distinct if f not in known_forms)
        cur = curated.get(p)
        rows.append({
            "word": p, "count": count, "type": kind,
            "tone_only": "yes" if len(nuclei) == 1 else "",
            "vocative_only": "yes" if minor else "",
            "forms": " ; ".join(cell),
            "kirtis_knows": ", ".join(f"{f}:{c}" for f, c in known),
            "kirtis_missing": ", ".join(missing),
            "kirtis_curated": ", ".join(cur) if cur else "",
            "glosses": glosses,
        })

    rows.sort(key=lambda r: -r["count"])
    cols = ["word", "count", "type", "tone_only", "vocative_only", "forms", "kirtis_knows", "kirtis_missing", "kirtis_curated", "glosses"]
    with open(a.out, "w", encoding="utf-8") as out:
        out.write("\t".join(cols) + "\n")
        for r in rows:
            out.write("\t".join(str(r[c]).replace("\t", " ") for c in cols) + "\n")

    # kirtis's curated forms that no Wiktionary cell of that spelling shows
    for w, cforms in sorted(curated.items()):
        shown = set(by_plain.get(w, {}))
        if not shown:
            continue
        bad = [f for f in cforms if norm(f).lower() not in shown]
        if bad:
            print(f"curated {w}: {', '.join(bad)} not in Wiktionary; Wiktionary has {', '.join(sorted(shown))}",
                  file=sys.stderr)

    n = defaultdict(int)
    for r in rows:
        n[r["type"]] += 1
    print(f"{len(rows)} homographs: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())), file=sys.stderr)


if __name__ == "__main__":
    main()
