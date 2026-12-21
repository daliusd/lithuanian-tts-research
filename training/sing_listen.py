#!/usr/bin/env python3
"""A listening page for the stress review: hear each doubtful word and pick its stress.

  python training/sing_listen.py page METADATA KIRTIS.json TEXTGRID_DIR VDU.json DIR
  python -m http.server --directory DIR 8000      # then open http://localhost:8000/listen.html
  python training/sing_listen.py merge DIR decisions.json
  python training/sing_listen.py excluded DIR --textgrids TG    # -> DIR/excluded.html
  python training/sing_listen.py readmit DIR decisions.json      # -> DIR/readmit.txt
  python training/sing_listen.py recheck DIR [--words w1 w2 ...] [--textgrids TG]  # -> DIR/recheck.html

page: DIR is the sing_review.py output folder, with the speaker's recordings in DIR/wavs/.
listen.html lists the open rows of words.tsv and contexts.tsv (empty fix, tier 1-8), the rows with a
"listen" note first. For every word it plays the word alone and in its sentence, shows each candidate
stress with which tool proposed it and how strongly the recording backs it (pitch model,
training/sing_prosody.py, via DIR/audio.json). Decisions stay in the browser until exported.
recheck: a second pass over words whose fix is in doubt: the words.tsv rows whose note says
"stress unchecked" plus any --words. Without --textgrids it plays whole sentences, the word
highlighted. Pick the correct form; when the speaker says it otherwise, write "speaker wrong" in the
note, and apply leaves those sentences out of training. Decisions merge the same way (merge DIR decisions.json).
excluded: one question per word that got a sentence left out of training (apply
--exclude-conflicts): did the speaker say it as written? readmit writes the sentences where every
such word was said as written to DIR/readmit.txt; apply then keeps them in training.
merge: writes exported decisions into the fix column with the note "listened", so
sing_review.py apply treats them as your own fixes: --follow-audio never overrides them.
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sing_review as sr  # noqa: E402

MAX_EXAMPLES = 4


def order(r):
    listen = "listen" in r.get("note", "")
    t = int(r["tier"])
    # tier 3 last: VDU and the recording already agree there
    return (not listen, {2: 0, 1: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 3: 7}.get(t, 8), -int(r.get("count") or 1))


def page(a):
    meta = sr.read_metadata(a.metadata)
    k = json.load(open(a.kirtis, encoding="utf-8"))
    per = sr.tokens_by_sentence([t for _, t in meta], k["tokens"])
    vdu = {}
    for uid, ws in json.load(open(a.vdu, encoding="utf-8")).items():
        for at, w, acc, kind in ws:
            vdu[(uid, at)] = (acc, kind)
    audio_path = os.path.join(a.dir, "audio.json")
    audio = json.load(open(audio_path, encoding="utf-8")) if os.path.exists(audio_path) else {}

    # every occurrence: times from the TextGrid word tier, audio stress log-probs from audio.json
    occ = {}
    by_word = collections.defaultdict(list)
    for (uid, text), toks in zip(meta, per):
        tg = os.path.join(a.textgrids, uid + ".TextGrid")
        if not os.path.exists(tg):
            continue
        words = [w for w in sr.read_tiers(tg)[1] if w[2]]
        toks = [(at, t) for at, t in toks if re.search(r"[^\W\d_]", t["word"])]
        if [t["word"].lower() for _, t in toks] != [w[2] for w in words]:
            continue
        starts = {m.start(): n for n, m in enumerate(sr.WORD_RE.finditer(text))}
        for (at, t), (s, e, _) in zip(toks, words):
            n = starts.get(at)
            x = audio.get(uid, {}).get(str(n)) if n is not None else None
            o = {"id": uid, "at": at, "len": len(t["word"]), "s": round(s, 3), "e": round(e, 3),
                 "sentence": text, "kirtis": t["kirtis"],
                 "vdu": vdu.get((uid, at), (None, None))[0],
                 "alts": [v["kirtis"] for v in t.get("variants", [])],
                 "lp": x["lp"] if x else None}
            occ[(uid, at)] = o
            by_word[t["word"].lower()].append(o)

    def candidates(os_, extra=()):
        seen = collections.OrderedDict()
        for o in os_:
            for form, who in [(o["kirtis"], "kirtis"), (o["vdu"], "VDU")] + [(f, "kirtis alt.") for f in o["alts"]]:
                if form:
                    key = sr.norm_form(form)
                    seen.setdefault(key, {"form": form.lower(), "by": []})
                    if who not in seen[key]["by"]:
                        seen[key]["by"].append(who)
        for f in extra:
            if f:
                seen.setdefault(sr.norm_form(f), {"form": f.lower(), "by": ["sheet"]})
        return list(seen.values())

    items = []
    rows = [r for r in csv.DictReader(open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t")
            if not r["fix"].strip() and int(r["tier"]) <= 8]
    for r in sorted(rows, key=order):
        os_ = by_word.get(r["word"], [])
        if not os_:
            continue
        ex = sorted(os_, key=lambda o: o["id"] != r["example_id"])[:MAX_EXAMPLES]
        items.append({"kind": "word", "key": r["word"], "tier": int(r["tier"]), "reason": r["reason"],
                      "count": int(r["count"]), "note": r["note"], "homograph": bool(r["homograph"]),
                      "cands": candidates(os_, r["vdu_suggests"].split()), "examples": ex})
    crow = [r for r in csv.DictReader(open(os.path.join(a.dir, "contexts.tsv"), encoding="utf-8"), delimiter="\t")
            if not r["fix"].strip() and int(r["tier"]) <= 8]
    for r in sorted(crow, key=order):
        o = occ.get((r["id"], int(r["char"])))
        if not o:
            continue
        items.append({"kind": "context", "key": f"{r['id']}@{r['char']}", "tier": int(r["tier"]),
                      "reason": r["reason"] + " (homograph: decide for this sentence)", "count": 1,
                      "note": r["note"], "homograph": True, "cands": candidates([o]), "examples": [o]})

    html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sing_listen.html"), encoding="utf-8").read()
    data = json.dumps({"items": items}, ensure_ascii=False).replace("</", "<\\/")
    out = os.path.join(a.dir, "listen.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html.replace("/*DATA*/null", data))
    print(f"wrote {out}: {sum(i['kind'] == 'word' for i in items)} words, "
          f"{sum(i['kind'] == 'context' for i in items)} homograph sentences")


def merge(a):
    dec = json.load(open(a.decisions, encoding="utf-8"))
    n = collections.Counter()
    for name, keyf in (("words.tsv", lambda r: r["word"]), ("contexts.tsv", lambda r: f"{r['id']}@{r['char']}")):
        path = os.path.join(a.dir, name)
        rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
        for r in rows:
            d = dec.get(keyf(r))
            if d and d.get("fix"):
                r["fix"] = d["fix"]
                r["note"] = "listened" + (f": {d['note']}" if d.get("note") else "")
                n[name] += 1
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    print(f"merged {n['words.tsv']} word and {n['contexts.tsv']} sentence decisions")


def recheck(a):
    rows = {r["word"]: r for r in csv.DictReader(open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t")}
    want = [w for w, r in rows.items() if "stress unchecked" in r["note"]]
    want += [w.lower() for w in a.words or [] if w.lower() not in want]
    audio_path = os.path.join(a.dir, "audio.json")
    audio = json.load(open(audio_path, encoding="utf-8")) if os.path.exists(audio_path) else {}
    reviewed = {r["id"]: r["accented"] for r in csv.DictReader(
        open(os.path.join(a.dir, "accented.reviewed.tsv"), encoding="utf-8"), delimiter="\t")}
    by_word = collections.defaultdict(list)
    wanted = set(want)

    def times(uid, plain):
        """word start/end from the TextGrid word tier, when it lines up with the sentence's words"""
        tg = os.path.join(a.textgrids, uid + ".TextGrid") if a.textgrids else None
        if not tg or not os.path.exists(tg):
            return None
        words = [w for w in sr.read_tiers(tg)[1] if w[2]]
        return words if [w[2] for w in words] == [m.group(0).lower() for m in plain] else None
    for r in csv.DictReader(open(os.path.join(a.dir, "accented.tsv"), encoding="utf-8"), delimiter="\t"):
        plain = list(sr.WORD_RE.finditer(r["plain"]))
        acc = list(sr.WORD_RE.finditer(r["kirtis"]))
        now = list(sr.WORD_RE.finditer(reviewed.get(r["id"], "")))
        tw = None
        for n, m in enumerate(plain):
            w = m.group(0).lower()
            if w not in wanted:
                continue
            x = audio.get(r["id"], {}).get(str(n))
            tw = tw or times(r["id"], plain) or []
            s_, e_ = (round(tw[n][0], 3), round(tw[n][1], 3)) if n < len(tw) else (None, None)
            by_word[w].append({"id": r["id"], "at": m.start(), "len": len(m.group(0)), "s": s_, "e": e_,
                               "sentence": r["plain"], "kirtis": acc[n].group(0) if n < len(acc) else "?",
                               "vdu": None, "alts": (x or {}).get("cands", []), "lp": x["lp"] if x else None,
                               "now": now[n].group(0) if len(now) == len(plain) else None,
                               "excluded": r["id"] not in reviewed})
    items = []
    for w in want:
        os_ = by_word.get(w)
        r = rows.get(w)
        if not os_ or not r:
            print(f"skipped {w!r}: not in words.tsv or no sentence", file=sys.stderr)
            continue
        seen = collections.OrderedDict()
        def add(form, who):
            if form and sr.stressed_index(form)[0] is not None:
                k = sr.norm_form(form)
                seen.setdefault(k, {"form": form.lower(), "by": []})
                if who not in seen[k]["by"]:
                    seen[k]["by"].append(who)
        for o in os_:
            add(o["kirtis"], "kirtis")
            add(o["now"], "in the data now")
        if r["fix"].strip().lower() not in ("", "ok"):
            add(r["fix"].strip(), "current fix")
        for f in r["vdu_suggests"].split():
            add(f, "VDU")
        for x in r["alternatives"].split():
            add(x.split(":")[0], "kirtis alt.")
        for o in os_:
            for f in o["alts"]:
                add(f, "pitch model cand.")
        note = r["note"] + ("; some sentences are excluded from training" if any(o["excluded"] for o in os_) else "")
        items.append({"kind": "word", "key": w, "tier": int(r["tier"]), "reason": r["reason"] or "recheck",
                      "count": int(r["count"] or 1), "note": note, "homograph": bool(r["homograph"]),
                      "cands": list(seen.values()), "examples": os_[:MAX_EXAMPLES]})
    html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sing_listen.html"), encoding="utf-8").read()
    html = html.replace('const STORE = "sing-listen-v1";', 'const STORE = "sing-recheck-v1";')
    html = html.replace("<title>Stress review: listen</title>", "<title>Stress review: recheck</title>")
    data = json.dumps({"items": items}, ensure_ascii=False).replace("</", "<\\/")
    out = os.path.join(a.dir, "recheck.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html.replace("/*DATA*/null", data))
    print(f"wrote {out}: {len(items)} words")


YES, NO = "yes: said as written", "no: said otherwise"


def excluded(a):
    audio = json.load(open(os.path.join(a.dir, "audio.json"), encoding="utf-8"))
    plain = {r["id"]: r["plain"] for r in csv.DictReader(
        open(os.path.join(a.dir, "accented.tsv"), encoding="utf-8"), delimiter="\t")}
    wrong = {r["word"] for r in csv.DictReader(open(os.path.join(a.dir, "words.tsv"), encoding="utf-8"), delimiter="\t")
             if re.search(r"speaker wrong|says it otherwise", r["note"], re.I)}
    items = []
    for r in csv.DictReader(open(os.path.join(a.dir, "excluded.tsv"), encoding="utf-8"), delimiter="\t"):
        uid, sent = r["id"], r["sentence"]
        toks = list(sr.WORD_RE.finditer(sent))
        ptoks = list(sr.WORD_RE.finditer(plain.get(uid, "")))
        tg = os.path.join(a.textgrids, uid + ".TextGrid") if a.textgrids else None
        tw = [w for w in sr.read_tiers(tg)[1] if w[2]] if tg and os.path.exists(tg) else []
        if [w[2] for w in tw] != [m.group(0).lower() for m in ptoks]:
            tw = []
        for part in r["words"].split("; "):
            word, margin = re.match(r"(.*) \(speaker ([^)]*)\)", part).groups()
            n = next((i for i, m in enumerate(toks) if m.group(0) == word), None)
            if n is None or (n < len(ptoks) and ptoks[n].group(0).lower() in wrong):
                continue
            x = audio.get(uid, {}).get(str(n)) or {}
            heard = ""
            if x.get("lp"):
                best = max(range(len(x["lp"])), key=lambda j: x["lp"][j])
                forms = [c for c in x.get("cands", []) if sr.stressed_index(c) == (best, len(x["lp"]))]
                heard = forms[0] if forms else f"syllable {best + 1}"
            ex = {"id": uid, "at": toks[n].start(), "len": len(word), "sentence": sent, "kirtis": word,
                  "vdu": None, "alts": [], "lp": None,
                  "s": round(tw[n][0], 3) if n < len(tw) else None, "e": round(tw[n][1], 3) if n < len(tw) else None}
            items.append({"kind": "word", "key": f"{uid}@{n}", "tier": 1, "reason": f"written {word}",
                          "count": 1, "note": f"the pitch model hears {heard} ({margin}); trust your ear",
                          "homograph": False, "examples": [ex],
                          "cands": [{"form": YES, "by": ["keep in training"]}, {"form": NO, "by": ["leave out"]}]})
    html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sing_listen.html"), encoding="utf-8").read()
    html = html.replace('const STORE = "sing-listen-v1";', 'const STORE = "sing-excluded-v1";')
    html = html.replace("<title>Stress review: listen</title>", "<title>Stress review: excluded sentences</title>")
    data = json.dumps({"items": items}, ensure_ascii=False).replace("</", "<\\/")
    out = os.path.join(a.dir, "excluded.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html.replace("/*DATA*/null", data))
    print(f"wrote {out}: {len(items)} words in {len({i['examples'][0]['id'] for i in items})} sentences")


def readmit(a):
    dec = json.load(open(a.decisions, encoding="utf-8"))
    per = collections.defaultdict(list)
    for key, d in dec.items():
        per[key.split("@")[0]].append(d.get("fix") == YES)
    path = os.path.join(a.dir, "readmit.txt")
    old = set(open(path, encoding="utf-8").read().split()) if os.path.exists(path) else set()
    new = {uid for uid, ok in per.items() if all(ok)}
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(f"{x}\n" for x in sorted(old | new)))
    print(f"{len(new)} of {len(per)} sentences said as written -> {path} ({len(old | new)} in all)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("page")
    for x in ("metadata", "kirtis", "textgrids", "vdu", "dir"):
        p.add_argument(x)
    m = sub.add_parser("merge")
    m.add_argument("dir")
    m.add_argument("decisions")
    r = sub.add_parser("recheck")
    r.add_argument("dir")
    r.add_argument("--words", nargs="*", help="more words.tsv words to recheck")
    r.add_argument("--textgrids", help="the speaker's TextGrids: play the word alone, not only the sentence")
    x = sub.add_parser("excluded")
    x.add_argument("dir")
    x.add_argument("--textgrids")
    y = sub.add_parser("readmit")
    y.add_argument("dir")
    y.add_argument("decisions")
    a = ap.parse_args()
    {"page": page, "merge": merge, "recheck": recheck, "excluded": excluded, "readmit": readmit}[a.cmd](a)


if __name__ == "__main__":
    main()
