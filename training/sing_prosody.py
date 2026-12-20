#!/usr/bin/env python3
"""Learn where this speaker puts stress from the recordings, then judge kirtis/VDU disagreements.

Needs numpy and praat-parselmouth (pip install praat-parselmouth numpy).

  python training/sing_prosody.py features METADATA KIRTIS.json TEXTGRID_DIR WAV_DIR OUT.pkl
  python training/sing_prosody.py model METADATA KIRTIS.json VDU.json OUT.pkl PROSODY.json

features: per word, per syllable nucleus (from SING's phoneme alignment): duration, pitch and
intensity measurements.
model: two small logistic models trained on words where kirtis (confident) and VDU (one stress)
agree, and tested on held-out words:
  - which syllable is stressed (a softmax over the word's syllables)
  - on a long stressed syllable, acute (falling) or circumflex (rising)
It then scores every word: PROSODY.json = {sentence id: {char offset: {"stress": [log-probability
per syllable], "type": [P(circumflex) per syllable]}}}, read by sing_review.py build --prosody.
Only pitch and intensity are used, not durations: see syllable_rows.
"""
import argparse
import collections
import json
import math
import multiprocessing
import os
import pickle
import random
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sing_review as sr  # noqa: E402

SONORANTS = {"l", "lʲ", "m", "mʲ", "n", "nʲ", "r", "rʲ"}
ACUTE, CIRC, GRAVE = "́", "̃", "̀"


def base_vowel(label):
    # SING marks a/e length (ɑˑ/ɐ, æˑ/ɛ) from a normative accentuator: drop it, it would leak
    return label.replace("ˑ", "").replace("ɑ", "ɐ").replace("æ", "ɛ")


def word_units(phones, a, b):
    """Syllable rhymes of a word: vowel run, plus a following sonorant before a consonant."""
    ph = [p for p in phones if p[0] >= a - 1e-6 and p[1] <= b + 1e-6]
    out, i = [], 0
    while i < len(ph):
        s, e, lab = ph[i]
        if lab and lab[0] in sr.IPA_VOWELS:
            labs = [lab]
            first_end = e
            j = i + 1
            while j < len(ph) and ph[j][2] and ph[j][2][0] in sr.IPA_VOWELS:
                labs.append(ph[j][2])
                e = ph[j][1]
                j += 1
            vowel_end = e
            nxt = ph[j][2] if j < len(ph) else None
            after = ph[j + 1][2] if j + 1 < len(ph) else None
            if nxt in SONORANTS and not (after and after[0] in sr.IPA_VOWELS):
                e = ph[j][1]
            out.append({"s": s, "e1": first_end, "ve": vowel_end, "e": e,
                        "v": "+".join(base_vowel(x) for x in labs)})
            i = j
        else:
            i += 1
    return out


def track(t, v, s, e):
    m = (t >= s) & (t <= e)
    return t[m], v[m]


def measure(job):
    uid, wav, words = job  # words: [(at, start, end, units, before_pause)]
    import parselmouth
    snd = parselmouth.Sound(wav)
    pitch = snd.to_pitch_ac(time_step=0.005, pitch_floor=60, pitch_ceiling=450)
    f0 = pitch.selected_array["frequency"]
    pt = pitch.xs()
    voiced = f0 > 0
    st = np.full_like(f0, np.nan)
    st[voiced] = 12 * np.log2(f0[voiced] / 100.0)
    inten = snd.to_intensity(minimum_pitch=60, time_step=0.005)
    it, iv = inten.xs(), inten.values[0]
    sent_st = np.nanmedian(st) if voiced.any() else np.nan
    out = {}
    for at, a, b, units, pause in words:
        feats = []
        for u in units:
            tt, ff = track(pt, st, u["s"], u["e"])
            ok = ~np.isnan(ff)
            ti, vi = track(it, iv, u["s"], u["ve"])
            f = {"dur": u["e"] - u["s"], "vdur": u["ve"] - u["s"], "d1": u["e1"] - u["s"], "v": u["v"],
                 "voiced": float(ok.mean()) if len(ok) else 0.0,
                 "int": float(vi.max()) if len(vi) else np.nan,
                 "int_mean": float(vi.mean()) if len(vi) else np.nan}
            if ok.sum() >= 3:
                x, y = tt[ok], ff[ok]
                f["f0"] = float(np.mean(y)) - sent_st
                f["f0max"] = float(np.max(y)) - sent_st
                f["slope"] = float(np.polyfit(x - x[0], y, 1)[0]) if x[-1] > x[0] else 0.0
                k = max(1, len(y) // 4)
                f["rise"] = float(np.mean(y[-k:]) - np.mean(y[:k]))  # end minus start, semitones
                f["peakpos"] = float((x[np.argmax(y)] - u["s"]) / max(u["e"] - u["s"], 1e-3))
            else:
                f.update(f0=np.nan, f0max=np.nan, slope=np.nan, rise=np.nan, peakpos=np.nan)
            feats.append(f)
        out[at] = {"units": feats, "pause": pause}
    return uid, out


def features(a):
    meta = sr.read_metadata(a.metadata)
    k = json.load(open(a.kirtis, encoding="utf-8"))
    per = sr.tokens_by_sentence([t for _, t in meta], k["tokens"])
    jobs, skipped = [], 0
    for (uid, _), toks in zip(meta, per):
        tg, wav = os.path.join(a.textgrids, uid + ".TextGrid"), os.path.join(a.wavs, uid + ".wav")
        if not (os.path.exists(tg) and os.path.exists(wav)):
            skipped += 1
            continue
        tiers = sr.read_tiers(tg)
        phones, all_words = tiers[0], tiers[1]
        words = [w for w in all_words if w[2]]
        toks = [(at, t) for at, t in toks if re.search(r"[^\W\d_]", t["word"])]
        if [t["word"].lower() for _, t in toks] != [w[2] for w in words]:
            skipped += 1
            continue
        ws = []
        for (at, t), (s, e, _) in zip(toks, words):
            nxt = [w for w in all_words if abs(w[0] - e) < 1e-6]
            ws.append((at, s, e, word_units(phones, s, e), not nxt or nxt[0][2] == ""))
        jobs.append((uid, wav, ws))
    print(f"{len(jobs)} sentences to measure, {skipped} skipped (no audio or tokenization differs)")
    res = {}
    with multiprocessing.Pool() as pool:
        for n, (uid, out) in enumerate(pool.imap_unordered(measure, jobs, chunksize=16), 1):
            res[uid] = out
            if n % 1000 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    pickle.dump(res, open(a.out, "wb"))
    print(f"wrote {a.out}")


# ---------------------------------------------------------------- model

def accent_marks(form):
    """Per orthographic vowel group: the accent mark on it (tilde on l/m/n/r counts for it)."""
    marks, prev = [], False
    for c in unicodedata.normalize("NFD", form.lower()):
        if c in sr.ACCENTS:
            if marks:
                marks[-1] = c
        elif not unicodedata.combining(c):
            v = c in sr.ORTH_VOWELS
            if v and not prev:
                marks.append(None)
            prev = v
    return marks


def nan0(x):
    return 0.0 if x is None or (isinstance(x, float) and math.isnan(x)) else x


def syllable_rows(units):
    """Pitch and intensity per syllable, plus differences to the previous and next syllable.

    Word position is left out: the model should hear stress, not guess it. Duration is left out
    too: SING's phoneme labels mark a/e length (and the first half of diphthongs) from their own
    accentuator and the aligner follows them, so durations partly repeat that accentuator. On held-out
    SAU words, duration added ~4 points (89% vs 85%) but is not independent where it matters."""
    n = len(units)
    ints = [u["int"] for u in units if not math.isnan(u["int"])]
    imax = max(ints) if ints else 0.0
    f0s = [u["f0"] for u in units if not math.isnan(u["f0"])]
    fm = float(np.mean(f0s)) if f0s else 0.0
    base = []
    for u in units:
        hf = not math.isnan(u["f0"])
        base.append([u["int"] - imax if not math.isnan(u["int"]) else -10.0,
                     u["int_mean"] - imax if not math.isnan(u["int_mean"]) else -15.0,
                     u["f0"] - fm if hf else 0.0, u["f0max"] - fm if hf else 0.0,
                     nan0(u["rise"]), nan0(u["slope"]) / 10, nan0(u["peakpos"]), float(hf), u["voiced"]])
    base = np.array(base)
    zero = np.zeros(base.shape[1])
    return np.array([np.concatenate([base[j], base[j - 1] - base[j] if j > 0 else zero,
                                     base[j + 1] - base[j] if j < n - 1 else zero]) for j in range(n)])


def type_row(u):
    """Accent type cues of one long syllable: pitch contour only (durations leak, see syllable_rows)."""
    two = "+" in u["v"]
    mixed = u["dur"] - u["vdur"] > 1e-4
    return [nan0(u["rise"]), nan0(u["slope"]) / 10, nan0(u["peakpos"]), float(not math.isnan(u["rise"])),
            u["voiced"], float(two), float(mixed), float(not two and not mixed)]


def make_net(d, hidden=64):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))


def fit(data, grouped, epochs=300):
    """data: grouped -> [(X [n, d], index of the stressed row)], else [(x [d], label 0/1)].
    Returns a scoring function X -> scores (grouped: log-softmax per word; else P(label 1))."""
    import torch
    torch.manual_seed(0)
    allX = np.vstack([X for X, _ in data]) if grouped else np.array([x for x, _ in data])
    mu, sd = allX.mean(0), allX.std(0) + 1e-6
    X = torch.tensor((allX - mu) / sd, dtype=torch.float32)
    net = make_net(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    if grouped:
        sizes = [len(g[0]) for g in data]
        seg = torch.repeat_interleave(torch.arange(len(data)), torch.tensor(sizes))
        starts = np.cumsum([0] + sizes[:-1])
        tgt = torch.tensor([s0 + y for s0, (_, y) in zip(starts, data)])
    else:
        y = torch.tensor([float(v) for _, v in data])
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        sc = net(X).squeeze(1)
        if grouped:
            mx = torch.zeros(len(data)).index_reduce_(0, seg, sc.detach(), "amax", include_self=False)
            lse = torch.log(torch.zeros(len(data)).index_add_(0, seg, torch.exp(sc - mx[seg]))) + mx
            loss = (lse - sc[tgt]).mean()
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(sc, y)
        loss.backward()
        opt.step()
    net.eval()

    def score(Xn):
        with torch.no_grad():
            s = net(torch.tensor((np.asarray(Xn) - mu) / sd, dtype=torch.float32)).squeeze(1).numpy()
        if grouped:
            return s - (s.max() + np.log(np.exp(s - s.max()).sum()))
        return 1 / (1 + np.exp(-s))
    return score


def model(a):
    meta = sr.read_metadata(a.metadata)
    k = json.load(open(a.kirtis, encoding="utf-8"))
    per = sr.tokens_by_sentence([t for _, t in meta], k["tokens"])
    vdu = {}
    for uid, ws in json.load(open(a.vdu, encoding="utf-8")).items():
        for at, w, acc, kind in ws:
            vdu[(uid, at)] = (acc, kind)
    feats = pickle.load(open(a.features, "rb"))

    words = []  # (uid, at, token, units, pause, gold)
    for (uid, _), toks in zip(meta, per):
        f = feats.get(uid)
        if not f:
            continue
        for at, t in toks:
            x = f.get(at)
            if not x or not x["units"]:
                continue
            marks = accent_marks(t["kirtis"])
            if len(marks) != len(x["units"]):
                continue
            v = vdu.get((uid, at))
            gold = (sr.risk(t) >= 0.999 and not t.get("homograph") and v is not None and v[1] == "ONE"
                    and sr.norm_form(v[0]) == sr.norm_form(t["kirtis"]))
            words.append((uid, at, t, x["units"], x["pause"], gold, marks))
    print(f"{len(words)} words measured, {sum(w[5] for w in words)} gold (kirtis sure and VDU agrees)")

    rnd = random.Random(0)
    uids = sorted({w[0] for w in words})
    rnd.shuffle(uids)
    test_uids = set(uids[: len(uids) // 5])

    # --- which syllable
    groups = []
    for uid, at, t, units, pause, gold, marks in words:
        si = next((j for j, m in enumerate(marks) if m), None)
        if gold and len(units) >= 2 and si is not None:
            groups.append((uid, syllable_rows(units), si))
    score = fit([(X, y) for u, X, y in groups if u not in test_uids], grouped=True)
    test = [(X, y) for u, X, y in groups if u in test_uids]
    right, margins = 0, []
    for X, y in test:
        lp = score(X)
        right += int(np.argmax(lp) == y)
        margins += [lp[y] - lp[j] for j in range(len(lp)) if j != y]
    margins = np.array(margins)
    print(f"stress position, held-out gold words: {right / len(test):.1%} right "
          f"(chance {np.mean([1 / len(X) for X, _ in test]):.1%})")
    for thr in (1, 2, 3):
        print(f"    true syllable vs another: other wins by log-odds > {thr}: {np.mean(margins < -thr):.1%}, "
              f"true wins by > {thr}: {np.mean(margins > thr):.1%}")
    score = fit([(X, y) for _, X, y in groups], grouped=True)

    # --- accent type on long stressed syllables (acute vs circumflex)
    tdata = []
    for uid, at, t, units, pause, gold, marks in words:
        if gold:
            for j, m in enumerate(marks):
                if m in (ACUTE, CIRC):
                    tdata.append((uid, type_row(units[j]), int(m == CIRC)))
    tscore = fit([(x, y) for u, x, y in tdata if u not in test_uids], grouped=False)
    te = [(x, y) for u, x, y in tdata if u in test_uids]
    p = tscore([x for x, _ in te])
    yt = np.array([y for _, y in te])
    conf = (p < 0.2) | (p > 0.8)
    print(f"accent type, held-out gold long syllables: {np.mean((p > 0.5) == yt):.1%} right "
          f"(always guessing the commoner type: {max(yt.mean(), 1 - yt.mean()):.1%}); "
          f"when sure (p<0.2 or >0.8): {np.mean(((p > 0.5) == yt)[conf]):.1%} right on {conf.mean():.0%} of them")
    for name, sel in (("diphthong", 5), ("mixed (al, ar...)", 6), ("long vowel", 7)):
        m = np.array([x[sel] == 1.0 for x, _ in te])
        if m.any():
            print(f"    {name:18s} {np.mean(((p > 0.5) == yt)[m]):.1%} right "
                  f"(commoner type {max(yt[m].mean(), 1 - yt[m].mean()):.1%}, n={m.sum()})")
    tscore = fit([(x, y) for _, x, y in tdata], grouped=False)

    out = collections.defaultdict(dict)
    for uid, at, t, units, pause, gold, marks in words:
        rec = {"type": [round(float(x), 3) for x in tscore([type_row(u) for u in units])]}
        if len(units) >= 2:
            rec["stress"] = [round(float(x), 3) for x in score(syllable_rows(units))]
        out[uid][str(at)] = rec
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    print(f"wrote {a.out}: {sum(len(v) for v in out.values())} words")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    for x in ("metadata", "kirtis", "textgrids", "wavs", "out"):
        f.add_argument(x)
    m = sub.add_parser("model")
    for x in ("metadata", "kirtis", "vdu", "features", "out"):
        m.add_argument(x)
    a = ap.parse_args()
    features(a) if a.cmd == "features" else model(a)


if __name__ == "__main__":
    main()
