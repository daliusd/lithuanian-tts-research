#!/usr/bin/env python3
"""Turn training/wiki_places.py output into stress proposals for words.tsv rows.

  python training/wiki_proposals.py DIR WIKI_PLACES.json OUT_PROPOSALS.json
  python training/name_rules.py METADATA DIR --proposals OUT_PROPOSALS.json --write

A word gets a proposal when Wikipedia's settlement infoboxes give it exactly one accented form
(several villages can share a spelling but differ in stress: those are left out). Rows that already
have a fix are checked instead: disagreements are printed, nothing is changed.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sing_review as sr  # noqa: E402


def main():
    d, wiki_path, out = sys.argv[1:4]
    wiki = json.load(open(wiki_path, encoding="utf-8"))
    props, disagree, ambiguous = {}, [], 0
    for r in csv.DictReader(open(os.path.join(d, "words.tsv"), encoding="utf-8"), delimiter="\t"):
        hits = wiki.get(r["word"])
        if not hits:
            continue
        forms = {sr.norm_form(h["form"]) for h in hits}
        if len(forms) > 1:
            ambiguous += 1
            continue
        form = forms.pop()
        why = f"Wikipedia: {hits[0]['title']} (class {hits[0]['class'] or '?'})"
        fix = r["fix"].strip()
        if fix:
            have = sr.norm_form(r["kirtis"].split("×")[0]) if fix.lower() == "ok" else sr.norm_form(fix)
            if have != form:
                disagree.append((r["word"], fix, r["note"][:60], form, why))
            continue
        props[r["word"]] = [form, why]
    json.dump(props, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"{len(props)} proposals, {ambiguous} spellings with several stresses skipped, "
          f"{len(disagree)} existing fixes disagree:")
    for x in disagree:
        print("  ", " | ".join(x))


if __name__ == "__main__":
    main()
