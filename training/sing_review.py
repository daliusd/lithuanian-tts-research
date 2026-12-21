#!/usr/bin/env python3
"""Stress-mark SING transcripts with kirtis and make review sheets for a human.

SING's TextGrids carry no stress (see training/README.md), so stress comes from kirtis.
kirtis is wrong sometimes; this script sorts its output so a person checks the risky
words first, and turns the corrections back into accented transcripts.

  # 1. kirtis over one speaker's sentences (one sentence per line)
  cut -d'|' -f2 SAU/metadata.csv | sed 's/^"//; s/"$//' > sau.txt
  kirtis accent --mode ensemble --user-lexicon lexicon/lt-stress-fixes.json \
      --json --file sau.txt > sau.kirtis.json

  # 2. review sheets
  python training/vdu_accent.py SAU/metadata.csv data/sing/sau/vdu.json   # optional second opinion
  python training/sing_review.py build SAU/metadata.csv sau.kirtis.json data/sing/sau \
      --textgrids SAU --vdu data/sing/sau/vdu.json

  # 3. fill the `fix` column in words.tsv / contexts.tsv, then:
  python training/sing_review.py apply data/sing/sau

Outputs of build (TSV, open in any spreadsheet):
  accented.tsv  id, plain text, kirtis text (all sentences)
  words.tsv     one row per distinct word form, riskiest first. A fix here applies to
                every occurrence (not allowed for homographs: fix those in contexts.tsv); `apply` also writes it to fixes.json (same format as
                lexicon/lt-stress-fixes.json) so the next kirtis run gets it right.
  contexts.tsv  one row per occurrence of a homograph kirtis wasn't sure about: the
                right stress depends on the sentence, so these are fixed one by one.
With --textgrids, rows carry a `tier` (1 = check first) that combines kirtis confidence with
duration evidence from the phoneme alignments: `duration` shows how much longer (in z-score
units) the alternative's stressed syllable is than kirtis's (+ = audio favours the alternative).
Write the corrected word in `fix` (e.g. ą́žuole), or `ok` to mark it checked; `note` is free
text. Rebuilding keeps both columns.
"""
import argparse
import collections
import csv
import json
import os
import re
import statistics
import sys
import unicodedata

csv.field_size_limit(sys.maxsize)


def read_metadata(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            uid, text = line.split("|")[:2]
            rows.append((uid, text.strip('"')))
    return rows


def tokens_by_sentence(sentences, tokens):
    """kirtis returns one flat token list for the whole file; give each token its sentence."""
    out = [[] for _ in sentences]
    i, pos = 0, 0
    for tok in tokens:
        while i < len(sentences):
            at = sentences[i].find(tok["word"], pos)
            if at >= 0:
                out[i].append((at, tok))
                pos = at + len(tok["word"])
                break
            i, pos = i + 1, 0
        else:
            sys.exit(f"token {tok['word']!r} not found in any sentence: input/output mismatch")
    return out


def risk(tok):
    """kirtis confidence; 0 when kirtis left the word unstressed."""
    if tok["source"] == "skip_unadapted":
        return 0.0
    return tok["confidence"]


# ---- duration evidence from SING's phoneme alignments -------------------------------------
# Stressed Lithuanian vowels are longer. For each word we compare the normalized duration of the
# syllable kirtis stressed with the syllable its best alternative stresses. On SAU the stressed
# syllable is the longest one 64% of the time for words kirtis is sure about (chance 39%), and the
# check got all five `ąžuole` (vocative vs locative) right. Durations are normalized per vowel type
# and position (inside the word / word-final / word-final before a pause): word-final vowels behave
# differently, and without this infinitives like bū́ti were flagged as būtì. With it, 2% of the words
# kirtis is sure about get a strong (>= 2) disagreement against 7% of those it is unsure about.

IPA_VOWELS = set("ɪɐɛʊɔiueoɑæ")
ORTH_VOWELS = set("aeiouyąęėįųū")
ACCENTS = {"̀", "́", "̃"}


def read_tiers(path):
    tg = open(path, encoding="utf-8").read()
    return [[(float(a), float(b), x) for a, b, x in re.findall(r'\n([\d.]+)\n([\d.]+)\n"(.*)"', t)]
            for t in re.split(r'"IntervalTier"\n', tg)[1:]]


def nuclei(phones):
    """Syllable nuclei: runs of adjacent vowel phonemes (SING splits diphthongs: jau = j ɛ ʊ)."""
    out, prev_vowel = [], False
    for a, b, p in phones:
        vowel = bool(p) and p[0] in IPA_VOWELS
        if vowel and prev_vowel:
            out[-1] = (out[-1][0], b, out[-1][2] + "+" + p)
        elif vowel:
            out.append((a, b, p))
        prev_vowel = vowel
    return out


def stressed_index(form):
    """Index of the stressed syllable (vowel group) in an accented word, and the group count."""
    groups, si, prev = 0, None, False
    for c in unicodedata.normalize("NFD", form.lower()):
        if c in ACCENTS:
            si = max(groups - 1, 0)  # tilde on l/m/n/r belongs to the vowel before it
        elif not unicodedata.combining(c):
            prev, was = c in ORTH_VOWELS, prev
            groups += prev and not was
    return si, groups


def duration_evidence(meta, per_sent, tg_dir, prefer=None):
    """{(sentence index, char offset): (delta, alternative form, involves final syllable)}.

    delta > 0: the alternative's syllable is longer than the one kirtis stressed (z-score units)."""
    samples = []
    for i, ((uid, _), toks) in enumerate(zip(meta, per_sent)):
        path = os.path.join(tg_dir, uid + ".TextGrid")
        if not os.path.exists(path):
            continue
        tiers = read_tiers(path)
        phones, all_words = tiers[0], tiers[1]
        words = [w for w in all_words if w[2]]
        toks = [(at, t) for at, t in toks if re.search(r"[^\W\d_]", t["word"])]
        if [t["word"].lower() for _, t in toks] != [w[2] for w in words]:
            continue  # tokenization differs (numbers, hyphens...): skip the sentence
        for (at, t), (a, b, _) in zip(toks, words):
            nu = nuclei([p for p in phones if p[0] >= a - 1e-6 and p[1] <= b + 1e-6])
            if len(nu) < 2:
                continue
            nxt = [w for w in all_words if abs(w[0] - b) < 1e-6]
            pause = not nxt or nxt[0][2] == ""
            last = len(nu) - 1
            # position class: 0 inside the word, 1 word-final, 2 word-final before a pause
            samples.append((i, at, t, [(p, e - s, 0 if j < last else 1 + pause) for j, (s, e, p) in enumerate(nu)]))

    by_type = collections.defaultdict(list)
    for *_, nu in samples:
        for p, d, pos in nu:
            by_type[(p, pos)].append(d)
            by_type[(p, None)].append(d)
    norm = {k: (statistics.mean(v), statistics.pstdev(v) or 1e-3) for k, v in by_type.items() if len(v) >= 20}

    def z(p, d, pos):
        m, sd = norm.get((p, pos)) or norm.get((p, None)) or (d, 1.0)
        return (d - m) / sd

    out = {}
    for i, at, t, nu in samples:
        chosen, n = stressed_index(t["kirtis"])
        if chosen is None or n != len(nu):
            continue
        zs = [z(*x) for x in nu]
        # compare with VDU's form when it stresses another syllable, else kirtis's best alternative
        candidates = ([(prefer or {}).get((meta[i][0], at))] if (prefer or {}).get((meta[i][0], at)) else [])
        candidates += [v["kirtis"] for v in t.get("variants", [])]
        for form in candidates:
            alt, m = stressed_index(form)
            if m == n and alt is not None and alt != chosen:
                out[(i, at)] = (zs[alt] - zs[chosen], form, n - 1 in (alt, chosen), "dur")
                break
    return out


WORD_RE = re.compile(r"[^\W\d_]+(?:[\u0300-\u036f]*[^\W\d_]*)*")


def name_splits(meta, per_sent):
    """Words that are a name in some sentences and a common word in others, with different stress:
    "Los Andželas" (lòs) vs "šuo lõs" (from lóti). Found where kirtis wrote different forms for the
    occurrences capitalized mid-sentence and the lowercase ones. Such words are reviewed per sentence."""
    groups = collections.defaultdict(lambda: collections.defaultdict(set))
    for (uid, text), toks in zip(meta, per_sent):
        for at, t in toks:
            w = t["word"]
            if not re.search(r"[^\W\d_]", w):
                continue
            start = at == 0 or re.search(r"[.!?…–—\"„“:(]\s*$", text[:at])
            grp = "name" if w[:1].isupper() and not start else "lower" if w[:1].islower() else None
            if grp:
                groups[w.lower()][grp].add(norm_form(t["kirtis"]))
    return {w for w, g in groups.items() if g["name"] and g["lower"] and not (g["name"] & g["lower"])}


def audio_choices(meta, per_sent, prosody_path, vdu):
    """Per sentence id: {word index: {"lp": [log P per syllable], "cands": [forms], "disputed": bool}}.
    Word index counts WORD_RE matches, so it finds the same word in the plain and accented text."""
    pro = json.load(open(prosody_path, encoding="utf-8"))
    out = {}
    for (uid, text), toks in zip(meta, per_sent):
        rec = pro.get(uid, {})
        starts = [m.start() for m in WORD_RE.finditer(text)]
        index = {st: n for n, st in enumerate(starts)}
        sent = {}
        for at, t in toks:
            r = rec.get(str(at))
            if not r or "stress" not in r or at not in index:
                continue
            v = vdu.get((uid, at))
            cands = [t["kirtis"]] + ([v[0]] if v and v[1] != "NONE" else []) + [x["kirtis"] for x in t.get("variants", [])]
            k_si = stressed_index(t["kirtis"])[0]
            disputed = (bool(t.get("homograph")) or risk(t) < 0.99
                        or (v is not None and v[1] == "ONE" and stressed_index(v[0])[0] != k_si))
            sent[index[at]] = {"lp": r["stress"], "cands": list(dict.fromkeys(cands)), "disputed": disputed}
        out[uid] = sent
    return out


def audio_evidence(meta, per_sent, prosody_path, prefer=None):
    """Like duration_evidence, from training/sing_prosody.py's pitch/intensity stress model:
    delta = log P(alternative's syllable) - log P(kirtis's syllable). On held-out SAU words the
    model found the stressed syllable 84% of the time; a wrong syllable won by > 2 in 1.8% of pairs."""
    pro = json.load(open(prosody_path, encoding="utf-8"))
    out = {}
    for i, ((uid, _), toks) in enumerate(zip(meta, per_sent)):
        rec = pro.get(uid, {})
        for at, t in toks:
            r = rec.get(str(at))
            if not r or "stress" not in r:
                continue
            lp = r["stress"]
            chosen, n = stressed_index(t["kirtis"])
            if chosen is None or n != len(lp):
                continue
            candidates = [(prefer or {}).get((uid, at))] if (prefer or {}).get((uid, at)) else []
            candidates += [v["kirtis"] for v in t.get("variants", [])]
            for form in candidates:
                alt, m = stressed_index(form)
                if m == n and alt is not None and alt != chosen:
                    out[(i, at)] = (lp[alt] - lp[chosen], form, n - 1 in (alt, chosen), "pitch")
                    break
    return out


# Order checked on SAU against reviewed homograph contexts: where kirtis is unsure and duration
# disagrees, the duration alternative was right 22 of 28 times; where kirtis is sure it was right
# only 14 of 81 times (mostly infinitives and sūnùs), so that tier comes late.
# "VDU" is Kirčiuoklis (training/vdu_accent.py), a dictionary-based accentuator independent of
# kirtis. When it knows only one stress for the spelling and that differs from kirtis, one of
# them is wrong (or the word is a homograph kirtis knows and Kirčiuoklis does not).
TIERS = {
    1: "VDU disagrees, recording sides with kirtis",
    2: "VDU disagrees, no audio evidence",
    3: "VDU disagrees, recording sides with VDU",
    4: "audio disagrees, kirtis unsure",
    5: "kirtis very unsure",
    6: "kirtis unsure",
    7: "audio disagrees, kirtis sure",
    8: "kirtis fairly sure, or weak disagreement",
    9: "probably fine",
}
# On SAU, where VDU (one stress) and kirtis stress different syllables, the recording favoured VDU
# 520 times and kirtis 155 times. SING's own phoneme labels (vowel length of a/e) sided with VDU
# 396 to 0, but they look generated by a similar normative accentuator, so they are not used here.


def norm_form(s):
    return unicodedata.normalize("NFC", s.lower())


def vdu_state(tok, v):
    """agree / one (VDU has one stress, different) / multi (VDU homograph default differs) / None."""
    if v is None or v[1] == "NONE":
        return None
    if v[1] != "ONE":
        # for a homograph Kirčiuoklis only shows its default form, without looking at context:
        # agreement proves nothing, disagreement is a weak hint
        return None if norm_form(v[0]) == norm_form(tok["kirtis"]) else "multi"
    return "agree" if norm_form(v[0]) == norm_form(tok["kirtis"]) else "one"


def tier(conf, dur, vdu=None, vdu_form=None):
    against = None if dur is None else dur[0]
    if vdu == "one":
        if dur is not None and norm_form(dur[1]) == norm_form(vdu_form):
            if against >= 1.0:
                return 3
            if against <= -1.0:
                return 1
        return 2
    if against is not None and against >= 1.2 and conf < 0.99:
        return 4
    if vdu == "agree" and (against is None or against < 2.0):
        return 9  # two independent accentuators agree and the recording does not object
    if conf < 0.5:
        return 5
    if against is not None and against >= 2.0:
        return 7
    if against is not None and against >= 1.2:
        return 8
    if against is not None and against <= -1.0:  # duration backs kirtis's choice
        return 9
    if conf < 0.9:
        return 6
    if conf < 0.99:
        return 8
    return 9


def fmt_vdu(v, state):
    if v is None:
        return ""
    if v[1] == "NONE":
        return "unknown to VDU"
    return {"agree": "= ", "one": "≠ ", "multi": "≠ (homograph) ", None: "(homograph) "}[state] + v[0]


def fmt_dur(dur):
    if dur is None:
        return ""
    delta, alt, final, src = dur
    return f"{delta:+.1f} {alt} ({src}" + (", final syl.)" if final else ")")


def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def previous_review(path, key):
    """fix/note already written in an earlier sheet, so rebuilding never loses review work."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {key(r): (r.get("fix", ""), r.get("note", "")) for r in csv.DictReader(f, delimiter="\t")
                if r.get("fix") or r.get("note")}


def build(a):
    meta = read_metadata(a.metadata)
    k = json.load(open(a.kirtis, encoding="utf-8"))
    accented = k["text"].split("\n")
    if len(accented) < len(meta):
        sys.exit(f"{len(meta)} sentences but kirtis returned {len(accented)} lines")
    per_sent = tokens_by_sentence([t for _, t in meta], k["tokens"])
    vdu = {}
    if a.vdu:
        for uid, words_ in json.load(open(a.vdu, encoding="utf-8")).items():
            for at, _, acc, kind in words_:
                vdu[(uid, at)] = (acc, kind)
    vdu_one = {key: acc for key, (acc, kind) in vdu.items() if kind == "ONE"}
    dur = duration_evidence(meta, per_sent, a.textgrids, prefer=vdu_one) if a.textgrids else {}
    n_pitch = 0
    if a.prosody:  # pitch/intensity evidence replaces duration where both exist
        pitch = audio_evidence(meta, per_sent, a.prosody, prefer=vdu_one)
        n_pitch = len(pitch.keys() - dur.keys())
        dur.update(pitch)
    os.makedirs(a.out, exist_ok=True)

    if a.prosody:
        with open(os.path.join(a.out, "audio.json"), "w", encoding="utf-8") as f:
            json.dump(audio_choices(meta, per_sent, a.prosody, vdu), f, ensure_ascii=False)
    write_tsv(os.path.join(a.out, "accented.tsv"), ["id", "plain", "kirtis"],
              [(uid, text, accented[i]) for i, (uid, text) in enumerate(meta)])

    prev_words = previous_review(os.path.join(a.out, "words.tsv"), lambda r: r["word"])
    prev_ctx = previous_review(os.path.join(a.out, "contexts.tsv"), lambda r: (r["id"], str(r["char"])))

    splits = name_splits(meta, per_sent)
    words = collections.OrderedDict()
    contexts = []
    for i, toks in enumerate(per_sent):
        uid, text = meta[i]
        for at, t in toks:
            if not re.search(r"[^\W\d_]", t["word"]):
                continue
            alts = " ".join(f"{v['kirtis']}:{v.get('prob', 0):.2f}" for v in t.get("variants", [])[:4])
            d = dur.get((i, at))
            v = vdu.get((uid, at))
            vs = vdu_state(t, v)
            tr = tier(risk(t), d, vs, v[0] if v else None)
            per_sentence = bool(t.get("homograph")) or t["word"].lower() in splits
            if per_sentence and (risk(t) < a.context_conf or tr <= 8 or (uid, str(at)) in prev_ctx
                                 or t["word"].lower() in splits):
                contexts.append((tr, risk(t), uid, at, t["word"], t["kirtis"], fmt_vdu(v, vs), fmt_dur(d),
                                 alts, text))
            w = words.setdefault(t["word"].lower(), {
                "n": 0, "tier": 10, "risk": 1.0, "forms": collections.Counter(), "homograph": False,
                "source": collections.Counter(), "for": 0, "against": 0, "worst": None,
                "vdu": collections.Counter(), "suggest": collections.Counter()})
            w["n"] += 1
            w["forms"][t["kirtis"].lower()] += 1
            w["source"][t["source"]] += 1
            w["homograph"] |= per_sentence
            w["risk"] = min(w["risk"], risk(t))
            if d is not None:
                w["against" if d[0] > 0 else "for"] += 1
            if vs:
                w["vdu"][vs] += 1
            if vs == "one":
                w["suggest"][norm_form(v[0])] += 1
            if (tr, risk(t)) < (w["tier"], w["worst"][1] if w["worst"] else 2):
                w["tier"], w["worst"] = tr, (uid, risk(t), text, alts, d)

    rows = []
    for key, w in words.items():
        forms = " ".join(f"{f}×{n}" if len(w["forms"]) > 1 else f for f, n in w["forms"].most_common())
        uid, _, text, alts, d = w["worst"]
        votes = f"{w['for']} for / {w['against']} against" if w["for"] + w["against"] else ""
        vdu_votes = " ".join(f"{k} {n}" for k, n in w["vdu"].most_common())
        suggest = " ".join(f for f, _ in w["suggest"].most_common())
        rows.append((w["tier"], TIERS[w["tier"]], f"{w['risk']:.3f}", key, forms, w["n"],
                     "yes" if w["homograph"] else "", suggest, vdu_votes, fmt_dur(d), votes, alts, uid, text)
                    + prev_words.get(key, ("", "")))
    # worst tier first; inside a tier the strongest duration evidence, then lowest confidence,
    # then frequent words (one fix covers more audio)
    rows.sort(key=lambda r: (r[0], -(float(r[9].split()[0]) if r[9] else -9), float(r[2]), -r[5]))
    write_tsv(os.path.join(a.out, "words.tsv"),
              ["tier", "reason", "confidence", "word", "kirtis", "count", "homograph", "vdu_suggests",
               "vdu_votes", "audio", "audio_votes", "alternatives", "example_id", "example",
               "fix", "note"], rows)

    contexts.sort(key=lambda r: (r[0], r[1]))
    write_tsv(os.path.join(a.out, "contexts.tsv"),
              ["tier", "reason", "confidence", "id", "char", "word", "kirtis", "vdu", "audio",
               "alternatives", "sentence", "fix", "note"],
              [(r[0], TIERS[r[0]], f"{r[1]:.3f}") + r[2:] + prev_ctx.get((r[2], str(r[3])), ("", ""))
               for r in contexts])
    kept = sum(1 for r in rows if r[-2] or r[-1]) + sum(1 for r in contexts if (r[2], str(r[3])) in prev_ctx)
    if kept:
        print(f"kept {kept} earlier fix/note entries")

    print(f"{len(meta)} sentences, {sum(w['n'] for w in words.values())} words, {len(words)} distinct; "
          f"audio evidence for {len(dur)} occurrences ({n_pitch} only from pitch), "
          f"VDU for {len(vdu)}")
    print("distinct words per tier (words.tsv):")
    for n, label in TIERS.items():
        print(f"  {n} {label:42s} {sum(1 for r in rows if r[0] == n):6d}")
    print(f"homograph occurrences to check in context (contexts.tsv): {len(contexts)}")
    for n, label in TIERS.items():
        c = sum(1 for r in contexts if r[0] == n)
        if c:
            print(f"  {n} {label:42s} {c:6d}")


# a note saying the form is right but the speaker said it otherwise (or may have): keep such sentences out
SPEAKER_WRONG = re.compile(r"speaker (wrong|unsure|says it otherwise|said it otherwise)", re.I)


def is_fix(v):
    return v and v.strip().lower() not in ("", "ok")


def match_case(src, fix):
    return fix[:1].upper() + fix[1:] if src[:1].isupper() else fix


def apply(a):
    acc = list(csv.DictReader(open(os.path.join(a.dir, "accented.tsv"), encoding="utf-8"), delimiter="\t"))
    word_fix = {}
    for r in csv.DictReader(open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t"):
        if not is_fix(r["fix"]):
            continue
        if r["homograph"]:
            # the right stress depends on the sentence (ąžuolè vs ą́žuole): never apply everywhere
            print(f"skipped word fix for homograph {r['word']!r}: fix it per sentence in contexts.tsv",
                  file=sys.stderr)
            continue
        word_fix[r["word"]] = r["fix"].strip()
    if a.accept_vdu:
        accept = {int(x) for x in a.accept_vdu.split(",")}
        n_vdu = 0
        for r in csv.DictReader(open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t"):
            sugg = r.get("vdu_suggests", "").split()
            if (int(r["tier"]) in accept and len(sugg) == 1 and not r["homograph"]
                    and not r["fix"].strip() and r["word"] not in word_fix):
                word_fix[r["word"]] = sugg[0]
                n_vdu += 1
        print(f"accepted {n_vdu} VDU suggestions from tiers {sorted(accept)}")
    ctx_fix = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a.dir, "contexts.tsv"), encoding="utf-8"), delimiter="\t"):
        if is_fix(r["fix"]):
            ctx_fix[r["id"]].append((r["kirtis"], r["fix"].strip()))

    def strip_accents(s):
        import unicodedata
        s = unicodedata.normalize("NFD", s)
        keep = "̨̇̌"  # ogonek, dot above (ė), caron (š ž č): letters, not stress
        return unicodedata.normalize("NFC", "".join(c for c in s if not unicodedata.combining(c) or c in keep))

    audio, audio_log, excluded = None, [], {}
    if a.follow_audio is not None or a.exclude_conflicts is not None:
        audio = json.load(open(os.path.join(a.dir, "audio.json"), encoding="utf-8"))
        manual = {(r["id"], r["kirtis"]) for r in csv.DictReader(
            open(os.path.join(a.dir, "contexts.tsv"), encoding="utf-8"), delimiter="\t")
            if is_fix(r["fix"]) and not r["note"].startswith("LLM")}
        manual_words = {r["word"] for r in csv.DictReader(
            open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t")
            if r["fix"].strip() and not r["note"].startswith("LLM")}
        # sentences checked by ear and said as written (sing_listen.py readmit)
        rp = os.path.join(a.dir, "readmit.txt")
        readmitted = set(open(rp, encoding="utf-8").read().split()) if os.path.exists(rp) else set()
        # fixes chosen by ear from this speaker's own recording: the pitch model must not overrule them
        heard_words = {r["word"] for r in csv.DictReader(
            open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t")
            if r["fix"].strip() and r["note"].startswith("listened") and not SPEAKER_WRONG.search(r["note"])}
        heard = {(r["id"], r["kirtis"]) for r in csv.DictReader(
            open(os.path.join(a.dir, "contexts.tsv"), encoding="utf-8"), delimiter="\t")
            if is_fix(r["fix"]) and r["note"].startswith("listened") and not SPEAKER_WRONG.search(r["note"])}

    def follow_audio(r, text):
        """On disputed words, use the candidate form whose stressed syllable the recording clearly
        prefers (log-odds >= --follow-audio) over the current one. Your own fixes are never changed."""
        info = audio.get(r["id"], {})
        orig = list(WORD_RE.finditer(r["kirtis"]))
        out, last = [], 0
        for n, m in enumerate(WORD_RE.finditer(text)):
            x = info.get(str(n))
            cur = m.group(0)
            new = cur
            if x and n < len(orig):
                si, ns = stressed_index(cur)
                changed_here = norm_form(cur) != norm_form(orig[n].group(0))
                mine = strip_accents(cur).lower() in manual_words or (r["id"], orig[n].group(0)) in manual
                by_ear = strip_accents(cur).lower() in heard_words or (r["id"], orig[n].group(0)) in heard
                if (mine and not by_ear and r["id"] not in readmitted and a.exclude_conflicts is not None and si is not None and ns == len(x["lp"])
                        and max(x["lp"]) - x["lp"][si] >= a.exclude_conflicts):
                    # your form is right but the speaker said it otherwise: keep the text, drop the sentence
                    excluded.setdefault(r["id"], []).append(f"{cur} (speaker {max(x['lp']) - x['lp'][si]:+.1f})")
                if (a.follow_audio is not None and (x["disputed"] or changed_here) and not mine
                        and si is not None and ns == len(x["lp"])):
                    best = None
                    for c in x["cands"] + [orig[n].group(0)]:
                        ci, nc = stressed_index(c)
                        if ci is not None and nc == ns and ci != si and (best is None or x["lp"][ci] > x["lp"][best[0]]):
                            best = (ci, c)
                    if best and x["lp"][best[0]] - x["lp"][si] >= a.follow_audio:
                        new = match_case(cur, best[1].lower())
                        audio_log.append((r["id"], n, cur, new, f"{x['lp'][best[0]] - x['lp'][si]:+.1f}", r["plain"]))
            out.append(text[last:m.start()] + new)
            last = m.end()
        return "".join(out) + text[last:]

    changed = 0
    for r in acc:
        text = r["kirtis"]
        for old, new in ctx_fix.get(r["id"], []):
            text = re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda m: match_case(m.group(0), new), text, count=1)

        def sub_word(m):
            key = strip_accents(m.group(0)).lower()
            return match_case(m.group(0), word_fix[key]) if key in word_fix else m.group(0)

        new_text = WORD_RE.sub(sub_word, text)
        if audio is not None:
            new_text = follow_audio(r, new_text)  # also collects --exclude-conflicts
        changed += new_text != r["kirtis"]
        r["kirtis"] = new_text

    write_tsv(os.path.join(a.dir, "accented.reviewed.tsv"), ["id", "plain", "accented"],
              [(r["id"], r["plain"], r["kirtis"]) for r in acc if r["id"] not in excluded])
    if a.exclude_conflicts is not None:
        write_tsv(os.path.join(a.dir, "excluded.tsv"), ["id", "words", "sentence"],
                  [(r["id"], "; ".join(excluded[r["id"]]), r["kirtis"]) for r in acc if r["id"] in excluded])
        print(f"left out {len(excluded)} sentences where your fix contradicts the recording -> excluded.tsv")
    with open(os.path.join(a.dir, "fixes.json"), "w", encoding="utf-8") as f:
        json.dump(word_fix, f, ensure_ascii=False, indent=2)
    if a.follow_audio is not None:
        write_tsv(os.path.join(a.dir, "audio_changes.tsv"), ["id", "word_index", "was", "now", "log_odds", "sentence"],
                  audio_log)
        print(f"followed the recording in {len(audio_log)} places -> audio_changes.tsv")
    print(f"{len(word_fix)} word fixes, {sum(map(len, ctx_fix.values()))} context fixes, "
          f"{changed} sentences changed -> accented.reviewed.tsv, fixes.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("metadata", help="SING SPK-v-meta metadata.csv")
    b.add_argument("kirtis", help="kirtis accent --json output for the same sentences")
    b.add_argument("out")
    b.add_argument("--textgrids", help="folder with the speaker's TextGrids: adds duration evidence")
    b.add_argument("--prosody", help="training/sing_prosody.py model output: pitch/intensity stress "
                                     "evidence, replaces duration where both exist")
    b.add_argument("--vdu", help="training/vdu_accent.py output: adds Kirčiuoklis as a second opinion")
    b.add_argument("--context-conf", type=float, default=0.99,
                   help="homographs below this confidence go to contexts.tsv")
    b.set_defaults(func=build)
    ap = sub.add_parser("apply")
    ap.add_argument("dir")
    ap.add_argument("--follow-audio", type=float, metavar="LOG_ODDS",
                    help="needs build --prosody: on disputed words (VDU and kirtis differ, homographs, kirtis "
                         "unsure, or fixed), use the candidate stress the recording prefers by at least this "
                         "much, e.g. 3. Fixes you wrote yourself (note not starting with 'LLM') are kept")
    ap.add_argument("--exclude-conflicts", type=float, metavar="LOG_ODDS",
                    help="needs build --prosody: leave out of accented.reviewed.tsv the sentences where one of "
                         "your own fixes (note not starting with 'LLM') puts the stress on a syllable the "
                         "speaker did not stress, by at least this much (e.g. 1.5); listed in excluded.tsv. "
                         "Fixes chosen by listening (note 'listened') are trusted over the pitch model, "
                         "unless the note says 'speaker wrong' or 'speaker unsure'")
    ap.add_argument("--accept-vdu", metavar="TIERS",
                    help="use VDU's form for unreviewed words.tsv rows in these tiers, e.g. 3 or 2,3 "
                         "(never for homographs, never over a fix you wrote)")
    ap.set_defaults(func=apply)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
