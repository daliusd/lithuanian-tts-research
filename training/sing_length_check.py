#!/usr/bin/env python3
"""Compare the stress implied by SING's phoneme labels with the reviewed stress.

  python training/sing_length_check.py DIR TEXTGRID_DIR OUT.tsv      # DIR: sing_review.py folder

SING's transcripts have no stress marks, but its phoneme tier shows a/e length, and that follows stress:
long (ɑˑ, æˑ) = a circumflex a/e (nãmas), or an acute ai/au/ei/al/an/er... (láukas, várna); short (ɐ, ɛ) =
anything else. So a length label that doesn't fit the word's stress is a mismatch. Only a and e can be
checked: i, u, o and the always-long vowels look the same with and without stress.

OUT.tsv has one row per word form and label pattern, most frequent first. For each occurrence:
  vdu        VDU Kirčiuoklis's form (DIR/vdu.json): does it fit our stress, SING's labels, or neither?
  recording  the pitch model's most likely stressed syllable (DIR/prosody.json): on the syllable we mark,
             or on another? It says nothing about acute against circumflex on the same syllable.
  duration   how long the disputed vowel lasts: "ours" / "SING" when it is nearer the median of the short or
             long vowels where stress and label agree (same vowel type; not the last syllable, which is
             lengthened anyway), "unclear" in the middle third. Uses no accentuation tool's opinion of the word.
OUT.occurrences.tsv lists every occurrence with its sentence id and time. `status` is "report" when VDU gives our
stress and the duration doesn't contradict it, otherwise "unsure": our stress may be the wrong one there.
"""
import collections
import csv
import json
import os
import re
import statistics
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sing_review as sr  # noqa: E402

MARKS = "\u0300\u0301\u0303"
GRAVE, ACUTE, CIRC = MARKS
VOWELS = "aąeęėiįyouųū"
WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*")


def nfc(s):
    return unicodedata.normalize("NFC", s)


def plain(s):
    return nfc("".join(c for c in unicodedata.normalize("NFD", s) if c not in MARKS)).lower()


def nuclei(word):
    """[(letters, sonorant after it, stress mark)] for each vowel run of a stressed word"""
    let = []
    for c in unicodedata.normalize("NFD", nfc(word).lower()):
        if c in MARKS and let:
            let[-1][1] = c
        elif unicodedata.combining(c) and let:
            let[-1][0] = nfc(let[-1][0] + c)
        else:
            let.append([c, ""])
    out, i = [], 0
    while i < len(let):
        if let[i][0] not in VOWELS:
            i += 1
            continue
        j = i
        while j + 1 < len(let) and let[j + 1][0] in VOWELS:
            j += 1
        run = let[i:j + 1]
        if len(run) > 1 and i > 0 and run[0] == ["i", ""] and run[1][0] in "aąoųūuę":
            run = run[1:]  # i only softens the consonant
        mark = "".join(m for _, m in run)
        son = ""
        if len(run) == 1 and j + 1 < len(let) and let[j + 1][0] in "lmnr" and (
                j + 2 >= len(let) or let[j + 2][0] not in VOWELS):
            son, mark = let[j + 1][0], mark + let[j + 1][1]
        out.append(("".join(c for c, _ in run), son, mark))
        i = j + 1
    return out


def lengths(word):
    """per nucleus: True long, False short, None can't tell"""
    out = []
    for v, son, mark in nuclei(word):
        if v in ("a", "e"):
            out.append(mark == (ACUTE if son else CIRC))
        else:
            out.append(mark == ACUTE if v in ("ai", "au", "ei") else None)
    return out


def kind(nucleus):
    v, son, _ = nucleus
    return "diphthong" if len(v) > 1 else "sonorant" if son else "open"


def first_vowels(phones):
    """duration in ms of the first phone of each vowel run"""
    out, prev = [], False
    for s, e, p in phones:
        vowel = p[0] in sr.IPA_VOWELS
        if vowel and not prev:
            out.append(1000 * (e - s))
        prev = vowel
    return out


def labels(phones):
    """vowel runs of SING phones -> True long / False short"""
    out = []
    prev = False
    for p in phones:
        vowel = p[0] in sr.IPA_VOWELS
        if vowel and prev:
            out[-1].append(p)
        elif vowel:
            out.append([p])
        prev = vowel
    return [any(x in ("ɑˑ", "æˑ") for x in r) for r in out]


def fits(word, lab):
    e = lengths(word)
    return len(e) == len(lab) and all(x is None or x == y for x, y in zip(e, lab))


def main(d, tgs, out):
    vdu = json.load(open(os.path.join(d, "vdu.json"), encoding="utf-8"))
    pro = json.load(open(os.path.join(d, "prosody.json"), encoding="utf-8"))
    text = {r["id"]: r["plain"] for r in csv.DictReader(open(os.path.join(d, "accented.tsv"), encoding="utf-8"), delimiter="\t")}
    n = collections.Counter()
    total = collections.Counter()
    groups = collections.defaultdict(list)
    ref = collections.defaultdict(list)  # (vowel type, long) -> durations where stress and label agree
    for r in csv.DictReader(open(os.path.join(d, "accented.reviewed.tsv"), encoding="utf-8"), delimiter="\t"):
        uid = r["id"]
        ph, wd = sr.read_tiers(os.path.join(tgs, uid + ".TextGrid"))[:2]
        wd = [w for w in wd if w[2]]
        toks = WORD.findall(nfc(r["accented"]))
        at = [m.start() for m in WORD.finditer(text[uid])]
        if not len(toks) == len(wd) == len(at) or [plain(t) for t in toks] != [plain(w[2]) for w in wd]:
            n["sentences skipped"] += 1
            continue
        v = {x[0]: x[2] for x in vdu.get(uid, [])}
        for k, (t, (a, b, _)) in enumerate(zip(toks, wd)):
            seg = [p for p in ph if p[0] >= a - 1e-6 and p[1] <= b + 1e-6 and p[2]]
            pp = [p[2] for p in seg]
            exp, lab = lengths(t), labels(pp)
            total[plain(t)] += 1
            if len(exp) != len(lab):
                n["words not aligned"] += 1
                continue
            if all(x is None for x in exp):
                n["words without a/e to check"] += 1
                continue
            n["words checked"] += 1
            ms, nuc = first_vowels(seg), nuclei(t)
            bad = []
            for i, (x, y) in enumerate(zip(exp, lab)):
                if x is None:
                    continue
                if x != y:
                    bad.append((kind(nuc[i]), x, ms[i], i == len(exp) - 1))
                elif i < len(exp) - 1:
                    ref[kind(nuc[i]), x].append(ms[i])
            if fits(t, lab):
                continue
            n["mismatches"] += 1
            f = v.get(at[k])
            f = nfc(f).lower() if f else ""
            who = "none" if not f or plain(f) != plain(t) else "ours" if nfc(t).lower() == f else \
                "SING" if fits(f, lab) else "neither"
            lp = (pro.get(uid, {}).get(str(at[k])) or {}).get("stress")
            mine = [i for i, x in enumerate(nuclei(t)) if x[2]]
            rec = "none" if not lp or len(lp) < 2 or len(lp) != len(exp) or not mine else \
                "ours" if max(range(len(lp)), key=lp.__getitem__) == mine[0] else "other"
            groups[(nfc(t).lower(), " ".join(pp))].append((uid, a, b, f, who, rec, text[uid], bad))
    med = {k: statistics.median(x) for k, x in ref.items()}
    print("median ms where stress and label agree:", {f"{a} {'long' if b else 'short'}": round(m) for (a, b), m in med.items()})

    def judge(bad):
        got = set()
        for k, x, ms, last in bad:
            if last:
                continue
            at = (ms - med[k, False]) / (med[k, True] - med[k, False])  # 0 short, 1 long
            got.add("unclear" if 1 / 3 < at < 2 / 3 else "ours" if (at > 0.5) == x else "SING")
        return got.pop() if len(got) == 1 else "unclear" if got else "none"
    groups = {k: [x[:7] + (judge(x[7]), " ".join(str(round(z[2])) for z in x[7])) for x in occ] for k, occ in groups.items()}
    status = lambda x: "report" if x[4] == "ours" and x[7] != "SING" else "unsure"  # noqa: E731
    rows = sorted(groups.items(), key=lambda x: (-len(x[1]), x[0]))
    with open(out, "w", encoding="utf-8", newline="") as f, \
            open(out.replace(".tsv", ".occurrences.tsv"), "w", encoding="utf-8", newline="") as g:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        o = csv.writer(g, delimiter="\t", lineterminator="\n")
        w.writerow("status mismatches word_count our_stress sing_phones a_e_expected a_e_labelled vdu_form vdu_agrees_with recording_same_syllable recording_other_syllable duration_agrees_with median_ms example_id example".split())
        o.writerow("status id start end our_stress sing_phones vdu_form vdu_agrees_with recording duration_agrees_with ms sentence".split())
        show = lambda xs: " ".join("·" if x is None else "long" if x else "short" for x in xs)  # noqa: E731
        for (t, pp), occ in rows:
            who = collections.Counter(x[4] for x in occ)
            rec = collections.Counter(x[5] for x in occ)
            exp, lab = lengths(t), labels(pp.split())
            dur = collections.Counter(x[7] for x in occ)
            st = collections.Counter(status(x) for x in occ).most_common(1)[0][0]
            w.writerow([st, len(occ), total[plain(t)], t, pp, show(exp),
                        show(y if x is not None else None for x, y in zip(exp, lab)),
                        " ".join(sorted({x[3] for x in occ if x[3]})), " ".join(f"{a}:{c}" for a, c in who.most_common()),
                        rec["ours"], rec["other"], " ".join(f"{a}:{c}" for a, c in dur.most_common()),
                        round(statistics.median(float(x[8].split()[0]) for x in occ)), occ[0][0], occ[0][6]])
            for x in occ:
                o.writerow([status(x), x[0], f"{x[1]:.3f}", f"{x[2]:.3f}", t, pp, x[3], x[4], x[5], x[7], x[8], x[6]])
    print(dict(n), len(rows), "word forms/patterns")
    c = collections.Counter((status(x), x[4], x[7]) for occ in groups.values() for x in occ)
    for k, m in c.most_common():
        print(f"  {k[0]}: VDU agrees with {k[1]:8} duration with {k[2]:8} {m}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
