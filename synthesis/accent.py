#!/usr/bin/env python3
"""Stress-mark Lithuanian text with kirtis, and settle the words where the tools disagree or are
unsure by checking dictionaries.

kirtis marks every word. For each word, up to three engines say which stressed forms are possible:

  kirtis   its own variant list, with a meaning and a probability for each
  Liepa    the stress engine of the LIEPA synthesizer (phonology_engine): every grammatical
           reading it finds, with the rule behind it
  VDU      Kirčiuoklis at kalbu.vdu.lt, only with --vdu: the dictionary's variants and morphology

A word is looked into only when there is more than one candidate and either kirtis is not sure
(probability below --threshold, or its own "ambiguous" flag) or the engines' first choices
disagree. Words from --user-lexicon and kirtis's reviewed overrides are never re-decided. For each such word the script fetches the LKŽ entries and the
English Wiktionary inflection tables of its possible lemmas.

The script calls no LLM. It writes what it found to --review (Markdown), and someone (a person or
an agent following AGENTS.md) decides from those sources and writes --decisions (JSON):

  [{"id": "3#7", "word": "sūrio", "form": "sū́rio", "source": "wiktionary",
    "quote": "genitive sū́rio", "reason": "gabalėlis sūrio: cheese, sū́ris (1)"}]

A decision is applied only when its form is one of the candidates and its quote shows that form;
a quote from LKŽ or Wiktionary must also be found in the fetched text (parts skipped with "..."
are allowed). "form": null means no source settles it: kirtis's form stays and the word is marked
for listening. A decision also counts for a word the review does not list, because the engines were
sure of it; if only VDU knows the form, apply the decisions with --vdu.

  .venv-kirtis/bin/python synthesis/accent.py texts/x.txt --review x.review.md --out /dev/null
  # decide, write x.decisions.json, then:
  .venv-kirtis/bin/python synthesis/accent.py texts/x.txt --decisions x.decisions.json \
      --out texts/x.accented.txt --report x.report.tsv

Measure against text checked by ear (tab-separated id, plain, accented with a header):

  .venv-kirtis/bin/python synthesis/accent.py --eval data/sing/sau/accented.reviewed.tsv --sample 200

LKŽ and Wiktionary pages and VDU lookups are cached under data/accent-cache/.
Setup for Liepa on macOS: synthesis/liepa/build_phonology_engine.sh.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from kirtis.phonology import normalize_kirtis, validate_kirtis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "accent-cache")
ACCENTS = "\u0300\u0301\u0303"  # grave, acute, tilde
LIEPA_MARK = {0: "\u0300", 1: "\u0301", 2: "\u0303"}
WORD_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*(?:-[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*)*")


def nfc(s):
    return unicodedata.normalize("NFC", s)


def strip(s):
    """Remove stress marks only; keep ą, ė, ū and the rest."""
    return nfc("".join(c for c in unicodedata.normalize("NFD", s) if c not in ACCENTS))


def key(form):
    return nfc(form).lower()


def match_case(src, form):
    if len(src) > 1 and src.isupper():
        return form.upper()
    if src[:1].isupper():
        return form[:1].upper() + form[1:]
    return form.lower()


# ---------------------------------------------------------------- engines

class Liepa:
    def __init__(self):
        from phonology_engine import PhonologyEngine
        self.pe = PhonologyEngine()

    def words(self, line):
        # the native engine reads Windows-1257; anything else would make it fail
        safe = "".join(c if c.encode("cp1257", "ignore") else " " for c in line)
        try:
            out = []
            for word_details, *_ in self.pe.process(safe):
                out.extend(word_details)
            return out
        except Exception as e:  # one odd sentence must not stop the run
            print(f"liepa: {e}: {line[:60]}", file=sys.stderr)
            return []

    @staticmethod
    def candidates(src, detail):
        """[(form, meaning, selected)] for one word, in src's spelling and case."""
        opts = detail.get("stress_options") or {}
        decoded = opts.get("decoded_options") or []
        out, seen = [], set()
        for n, (opt, dec) in enumerate(zip(opts.get("options") or [], decoded)):
            letter, stype = opt[0], opt[1]
            if letter >= len(src) or stype not in LIEPA_MARK:
                continue
            form = nfc(src[: letter + 1] + LIEPA_MARK[stype] + src[letter + 1:])
            if validate_kirtis(form):
                # Liepa writes an acute on short i/u (ílgą, búlves) where the standard mark is a grave
                form = nfc(src[: letter + 1] + LIEPA_MARK[0] + src[letter + 1:])
                if stype != 1 or validate_kirtis(form):
                    continue
            meaning = ", ".join(str(dec[k]) for k in ("number", "grammatical_case") if dec.get(k)) or dec.get("rule", "")
            if key(form) not in seen:
                seen.add(key(form))
                out.append((form, meaning, n == opts.get("selected_index", 0)))
        return out


class VDU:
    """Kirčiuoklis single-word lookups, cached. Please keep the pause: it is a public university service."""
    PAGE = "https://kalbu.vdu.lt/mokymosi-priemones/kirciuoklis/"
    AJAX = "https://kalbu.vdu.lt/ajax-call"
    UA = "Mozilla/5.0 (lithuanian-tts-research accent.py)"

    def __init__(self, pause=1.0):
        self.path = os.path.join(CACHE, "vdu_words.json")
        self.cache = json.load(open(self.path, encoding="utf-8")) if os.path.exists(self.path) else {}
        self.pause, self.token = pause, None

    def _nonce(self):
        html = urllib.request.urlopen(urllib.request.Request(self.PAGE, headers={"User-Agent": self.UA}), timeout=60).read()
        m = re.search(rb'"NONCE":"([0-9a-f]+)"', html)
        if not m:
            raise RuntimeError("VDU page nonce not found; the site may have changed")
        return m.group(1).decode()

    def lookup(self, word):
        if word in self.cache:
            return self.cache[word]
        try:
            self.token = self.token or self._nonce()
            data = urllib.parse.urlencode({"action": "word_accent", "word": word, "nonce": self.token}).encode()
            req = urllib.request.Request(self.AJAX, data=data, headers={"User-Agent": self.UA})
            reply = json.loads(urllib.request.urlopen(req, timeout=60).read())
            groups = json.loads(reply["message"])[0] if reply.get("code") == 200 else []
            result = [[nfc(f), "; ".join(i.get("mi", "") for i in g.get("information", []))]
                      for g in groups for f in g.get("accented", [])]
        except Exception as e:
            print(f"vdu: {word}: {e}", file=sys.stderr)
            return []
        self.cache[word] = result
        time.sleep(self.pause)
        return result

    def save(self):
        os.makedirs(CACHE, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=0)


# ---------------------------------------------------------------- evidence

class Evidence:
    """Dictionary entries for a word's possible lemmas: LKŽ (accented headword, accent class) and
    English Wiktionary (full declension and conjugation tables with accents). Both are cached on
    disk and fetched with a pause: they are public services."""
    WIKT = "https://en.wiktionary.org/api/rest_v1/page/html/"
    UA = "Mozilla/5.0 (lithuanian-tts-research accent.py)"

    def __init__(self, pause=1.0):
        sys.path.insert(0, os.path.join(ROOT, "training"))
        import lkz_lookup
        from kirtis.morphology import MorphLexicon
        from kirtis.phonology import normalize_kirtis
        self.lkz_lookup = lkz_lookup
        self.lkz = lkz_lookup.Fetcher(os.path.join(CACHE, "lkz"), pause)
        self.wikt_dir = os.path.join(CACHE, "wiktionary")
        self.lexicon = MorphLexicon()
        self.norm = normalize_kirtis
        self.pause, self.last = pause, 0.0
        self.memo = {}

    def lemmas(self, tok, kirtis_token):
        out = []

        def add(lemma):
            lemma = strip(lemma or "").lower().strip()
            if lemma and lemma not in out and WORD_RE.fullmatch(unicodedata.normalize("NFD", lemma)):
                out.append(lemma)

        add(kirtis_token.get("lemma"))
        for v in kirtis_token.get("variants") or []:
            for m in re.findall(r"\(([^()?]+)\)", v.get("meaning", "")):
                if " " not in m.strip():
                    add(m)
        entry = self.lexicon.lookup(strip(tok["word"]).lower()) or {}
        for v in entry.get("variants") or []:
            add(v.get("lemma"))
        add(strip(tok["word"]).lower())  # the form itself may be a headword (adverbs, particles)
        return out[:4]

    def _lkz(self, lemma):
        try:
            return [e["text"][:350] for e in self.lkz_lookup.lookup(self.lkz, lemma)]
        except Exception as e:
            print(f"lkz: {lemma}: {e}", file=sys.stderr)
            return []

    def _wiktionary(self, lemma):
        os.makedirs(self.wikt_dir, exist_ok=True)
        cache = os.path.join(self.wikt_dir, hashlib.sha1(lemma.encode()).hexdigest() + ".html")
        if os.path.exists(cache):
            page = open(cache, encoding="utf-8").read()
        else:
            url = self.WIKT + urllib.parse.quote(lemma)
            page = None
            for attempt in range(4):
                time.sleep(max(0.0, self.last + self.pause - time.time()))
                self.last = time.time()
                try:
                    page = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": self.UA}),
                                                  timeout=60).read().decode("utf-8", "replace")
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        page = ""
                        break
                    err = e
                except OSError as e:
                    err = e
                time.sleep(5 * 2 ** attempt)  # rate limited or a network hiccup
            else:
                print(f"wiktionary: {lemma}: {err}", file=sys.stderr)
            if page is None:
                return ""
            with open(cache, "w", encoding="utf-8") as f:
                f.write(page)
        i = page.find('id="Lithuanian"')
        if i < 0:
            return ""
        page = page[i:]
        j = re.search(r'<h2[^>]*id="(?!Lithuanian)', page)
        page = page[: j.start()] if j else page
        t = re.sub(r"<style.*?</style>|<script.*?</script>", "", page, flags=re.S)
        t = re.sub(r"<(td|th|tr|li|p|h\d)[^>]*>", "\n", t)
        t = html.unescape(re.sub(r"<[^>]+>", " ", t))
        t = re.sub(r'^[^\n]*\n', "", t)  # the tag remains of the heading line
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n\s*\n+", "\n", t).strip()
        return self.norm(t)

    def for_lemma(self, lemma):
        if lemma not in self.memo:
            self.memo[lemma] = {"lkz": self._lkz(lemma), "wiktionary": self._wiktionary(lemma)}
        return self.memo[lemma]

    def gather(self, tok, kirtis_token):
        ev = {lemma: self.for_lemma(lemma) for lemma in self.lemmas(tok, kirtis_token)}
        listed = set()
        for e in ev.values():
            listed |= {key(w) for w in words(e["wiktionary"])}
        for c in tok["cands"].values():
            c["wiktionary"] = key(c["form"]) in listed
        return {lemma: e for lemma, e in ev.items() if e["lkz"] or e["wiktionary"]}


def compact_table(text, limit=3500):
    """Wiktionary text without etymology and references, cut to a size that fits many items."""
    text = re.split(r"\n(?:References|Further reading|Anagrams)\b", text)[0]
    text = re.sub(r"Etymology[^\n]*\n(?:.*\n){0,6}?(?=Pronunciation|Noun|Verb|Adjective|Adverb)", "", text)
    return text[:limit]


# ---------------------------------------------------------------- review and decisions

def item_markdown(it):
    lines = [f"### `{it['id']}` {it['word']} ({it['tok']['kind']})", "", f"> {it['marked']}", "", "Candidates:"]
    for c in it["cands"]:
        notes = "; ".join(f"{s}: {m}" if m else s for s, m in c["notes"])
        prob = f", kirtis p={c['prob']:.3f}" if c.get("prob") is not None else ""
        wk = "in Wiktionary tables" if c.get("wiktionary") else "not in Wiktionary tables"
        mark = " **(kirtis)**" if key(c["form"]) == key(it["tok"]["kirtis"]) else ""
        lines.append(f"- `{c['form']}`{mark}: {notes}{prob}; {wk}")
    if not it["evidence"]:
        lines += ["", "No LKŽ or Wiktionary entry found."]
    for lemma, e in it["evidence"].items():
        for entry in e["lkz"]:
            lines += ["", f"LKŽ *{lemma}*: {entry}"]
        if e["wiktionary"]:
            lines += ["", f"Wiktionary *{lemma}*:", "", "```", compact_table(e["wiktionary"]), "```"]
    return "\n".join(lines)


def check(it, d):
    """(applied form or None, note). See the module docstring for the rules."""
    if not d or not d.get("form"):
        return None, "no source settles it: listen"
    if strip(d.get("word", it["word"])).lower() != strip(it["word"]).lower():
        return None, f"decision is for {d.get('word')}, not {it['word']}"

    def norm(t):
        return re.sub(r"\s+", " ", normalize_kirtis(nfc(t))).strip().lower()

    form = key(normalize_kirtis(d["form"]))
    cand = next((c["form"] for c in it["cands"] if key(normalize_kirtis(c["form"])) == form), None)
    if not cand:
        return None, f"{d['form']} is not a candidate"
    q = norm(d.get("quote", ""))
    parts = [x.strip(" ,;") for x in re.split(r"\.\.\.|…", q)]
    if not any(form in {key(w) for w in words(x)} for x in parts):
        return None, "the quote does not show the form"
    if d.get("source", "").lower().startswith(("lkz", "lkž", "wiktionary")):
        fetched = norm(" ".join(" ".join(e["lkz"]) + " " + e["wiktionary"] for e in it["evidence"].values()))
        if not all(x in fetched for x in parts if x):
            return None, "the quote is not in the fetched LKŽ/Wiktionary text"
    return cand, "applied"


def load_decisions(path):
    if not path:
        return {}
    return {d["id"]: d for d in json.load(open(path, encoding="utf-8"))}


# ---------------------------------------------------------------- pipeline

class Accentuator:
    def __init__(self, a):
        from kirtis.engine import KirtisEngine
        self.kirtis = KirtisEngine(mode="ensemble", user_lexicon=a.user_lexicon)
        self.liepa = None if a.no_liepa else Liepa()
        self.vdu = VDU() if a.vdu else None
        self.evidence = None if a.no_evidence else Evidence()
        self.decisions = load_decisions(a.decisions)
        self.threshold = a.threshold
        self.vdu_all = a.vdu_all

    def analyse(self, sid, line):
        """Return (kirtis text, tokens) where each token knows its candidates and whether it is ambiguous."""
        res = self.kirtis.accentuate(line).to_dict()
        text, toks = res["text"], res["tokens"]
        liepa_words = self.liepa.words(line) if self.liepa else []
        cursor, lcur = 0, 0
        out = []
        for i, t in enumerate(toks):
            pos = text.find(t["kirtis"], cursor)
            if pos < 0:
                continue
            cursor = pos + len(t["kirtis"])
            tok = {"i": i, "pos": pos, "word": t["word"], "kirtis": nfc(t["kirtis"]), "source": t.get("source"), "kt": t,
                   "conf": t.get("confidence"), "cands": {}, "firsts": {}, "readings": {}}
            if not any(c.isalpha() for c in t["word"]):
                continue

            def add(form, src, meaning, prob=None):
                form = nfc(match_case(t["word"], form))
                if strip(form).lower() != strip(t["word"]).lower():
                    return
                c = tok["cands"].setdefault(key(form), {"form": form, "notes": [], "prob": None})
                c["notes"].append((src, meaning))
                if prob is not None:
                    c["prob"] = prob
                if meaning and meaning != "chosen":
                    tok["readings"].setdefault(src, {}).setdefault(key(form), set()).add(meaning)

            add(t["kirtis"], "kirtis", "chosen")
            for v in t.get("variants") or []:
                add(v["kirtis"], "kirtis", v.get("meaning", ""), v.get("prob"))
            tok["firsts"]["kirtis"] = key(t["kirtis"])

            target = strip(t["word"]).upper()
            for j in range(lcur, min(lcur + 6, len(liepa_words))):
                if liepa_words[j]["word"] == target:
                    lcur = j + 1
                    for form, meaning, selected in Liepa.candidates(t["word"], liepa_words[j]):
                        # Liepa's fallback verb rule and UNKNOWN say nothing about the reading
                        add(form, "liepa", "" if "taisytina" in meaning or meaning == "UNKNOWN" else meaning)
                        if selected:
                            tok["firsts"]["liepa"] = key(match_case(t["word"], form))
                    break
            out.append(tok)

        for tok in out:
            decided = f"{sid}#{tok['i']}" in self.decisions
            if not decided and tok["source"] in ("user_lexicon", "curated_override"):  # reviewed by a person against a dictionary
                tok["ambiguous"] = False
                continue
            disagree = len(set(tok["firsts"].values())) > 1
            # kirtis sets "ambiguous" when only a default chose between two words spelled the same (kelių, metro),
            # often with a confidence above the threshold
            unsure = (tok["conf"] or 0) < self.threshold or bool(tok["kt"].get("ambiguous"))
            # a decision written for a word is looked at even when the engines are sure (yra "falls apart")
            tok["ambiguous"] = decided or (len(tok["cands"]) > 1 and (disagree or unsure))
            if self.vdu and (tok["ambiguous"] or self.vdu_all):
                forms = self.vdu.lookup(strip(tok["word"]).lower())
                for form, meaning in forms:
                    f = nfc(match_case(tok["word"], form))
                    c = tok["cands"].setdefault(key(f), {"form": f, "notes": [], "prob": None})
                    c["notes"].append(("vdu", meaning))
                    if meaning:
                        tok["readings"].setdefault("vdu", {}).setdefault(key(f), set()).add(meaning)
                if forms and tok["firsts"]["kirtis"] not in {key(f) for f, _ in forms}:
                    tok["ambiguous"] = len(tok["cands"]) > 1
            # homograph: one engine itself gives two forms for two different readings, so the sentence
            # decides. disagree: the engines give different forms for the same reading, so a
            # dictionary decides.
            tok["kind"] = ""
            if tok["ambiguous"]:
                homograph = any(len(r) > 1 and len({frozenset(m) for m in r.values()}) > 1
                                for r in tok["readings"].values())
                tok["kind"] = "homograph" if homograph else "disagree"
        return text, out

    def run(self, sentences):
        """sentences: [(id, plain)] -> {id: (kirtis text, final text, decisions)}"""
        analysed = {}
        items = []
        for sid, line in sentences:
            text, toks = self.analyse(sid, line)
            analysed[sid] = (line, text, toks)
            for tok in toks:
                if not tok["ambiguous"]:
                    continue
                words = list(re.finditer(re.escape(strip(tok["word"])), line))
                n = sum(1 for t in toks if t["i"] < tok["i"] and strip(t["word"]) == strip(tok["word"]))
                if n < len(words):
                    m = words[n]
                    marked = line[: m.start()] + "⟦" + m.group() + "⟧" + line[m.end():]
                else:
                    marked = line + f"   [word: ⟦{tok['word']}⟧]"
                items.append({"id": f"{sid}#{tok['i']}", "word": tok["word"], "marked": marked,
                              "cands": list(tok["cands"].values()), "tok": tok, "sid": sid,
                              "evidence": self.evidence.gather(tok, tok["kt"]) if self.evidence else {}})
        if self.vdu:
            self.vdu.save()
        self.items = items

        results = {}
        decisions = {sid: [] for sid in analysed}
        for it in items:
            d = self.decisions.get(it["id"])
            tok = it["tok"]
            form, note = check(it, d)
            if d and d.get("form") and not form:
                print(f"decision {it['id']} {it['word']} not applied: {note}", file=sys.stderr)
            tok["final"] = form or tok["kirtis"]
            decisions[it["sid"]].append({"word": tok["word"], "kind": tok["kind"], "kirtis": tok["kirtis"],
                                         "final": tok["final"], "note": note, "cands": it["cands"],
                                         "answer": d or {}, "marked": it["marked"], "id": it["id"]})
        for sid, (line, text, toks) in analysed.items():
            final = text
            for tok in sorted(toks, key=lambda t: -t["pos"]):
                if tok.get("final") and tok["final"] != tok["kirtis"]:
                    final = final[: tok["pos"]] + tok["final"] + final[tok["pos"] + len(tok["kirtis"]):]
            results[sid] = (text, final, decisions[sid])
        return results


# ---------------------------------------------------------------- reports

def write_report(path, results):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "kind", "word", "kirtis", "final", "changed", "decision", "note",
                    "candidates", "source", "quote", "reason", "sentence"])
        for sid, (_, _, decs) in results.items():
            for d in decs:
                a = d["answer"]
                cands = " | ".join(c["form"] + " (" + "; ".join(f"{s}: {m}" if m else s for s, m in c["notes"])
                                   + ("; in Wiktionary tables" if c.get("wiktionary") else "") + ")"
                                   for c in d["cands"])
                one = lambda t: re.sub(r"\s+", " ", t or "")  # noqa: E731
                w.writerow([d["id"], d["kind"], d["word"], d["kirtis"], d["final"], int(d["final"] != d["kirtis"]),
                            a.get("form") or "", d["note"], cands, a.get("source", ""), one(a.get("quote")),
                            one(a.get("reason")), d["marked"]])


def words(s):
    return [nfc(m.group()) for m in WORD_RE.finditer(unicodedata.normalize("NFD", s))]


def evaluate(a, acc):
    rows = list(csv.DictReader(open(a.eval, encoding="utf-8"), delimiter="\t"))
    if a.sample:
        random.Random(a.seed).shuffle(rows)
        rows = rows[: a.sample]
    results = acc.run([(r["id"], r["plain"]) for r in rows])
    truth = {r["id"]: r["accented"] for r in rows}
    tot = k_ok = f_ok = 0
    stats = {}  # kind -> [words, kirtis right, final right, any candidate right]
    fixed, broke, both_wrong = [], [], []
    for sid, (ktext, final, decs) in results.items():
        gold, kw, fw = words(truth[sid]), words(ktext), words(final)
        if not (len(gold) == len(kw) == len(fw)):
            continue
        tot += len(gold)
        k_ok += sum(key(g) == key(k) for g, k in zip(gold, kw))
        f_ok += sum(key(g) == key(f) for g, f in zip(gold, fw))
        for d in decs:
            # find the decided word in the gold sentence by its position among same-spelled words
            idx = [n for n, k in enumerate(kw) if strip(k).lower() == strip(d["word"]).lower()]
            if not idx:
                continue
            n = idx[0] if len(idx) == 1 else next((n for n in idx if key(kw[n]) == key(d["kirtis"])), idx[0])
            g = gold[n]
            st = stats.setdefault(d["kind"], [0, 0, 0, 0])
            st[0] += 1
            st[1] += key(g) == key(d["kirtis"])
            st[2] += key(g) == key(d["final"])
            st[3] += key(g) in {key(c["form"]) for c in d["cands"]}
            entry = (sid, d["kind"], d["word"], d["kirtis"], d["answer"].get("form") or "none", d["final"], g,
                     d["answer"].get("reason", ""))
            if key(g) == key(d["final"]) != key(d["kirtis"]):
                fixed.append(entry)
            elif key(g) == key(d["kirtis"]) != key(d["final"]):
                broke.append(entry)
            elif key(g) != key(d["final"]):
                both_wrong.append(entry)
    print(f"sentences: {len(results)}  words compared: {tot}")
    if tot:
        print(f"all words      kirtis {k_ok}/{tot} ({100 * k_ok / tot:.2f}%)   with decisions {f_ok}/{tot} ({100 * f_ok / tot:.2f}%)")
    for kind, (n, k, f, c) in sorted(stats.items()):
        print(f"{kind:10} {n:4} words: kirtis right {k} ({100 * k / n:.1f}%), final right {f} ({100 * f / n:.1f}%), "
              f"right form among candidates {c} ({100 * c / n:.1f}%)")
    for title, lst in (("fixed", fixed), ("broke", broke), ("still differ from the reviewed text", both_wrong)):
        print(f"\n{title}: {len(lst)}")
        for sid, kind, w, k, llm, f, g, why in lst:
            print(f"  {w} [{kind}]: kirtis {k}, decision {llm}, final {f}, reviewed {g}  [{sid[:8]}] {why}")
    if a.report:
        write_report(a.report, results)
    if a.review:
        write_review(a.review, acc.items)


def write_review(path, items):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Words to decide ({len(items)})\n\nRules: AGENTS.md. Write decisions as JSON, see synthesis/accent.py.\n\n")
        f.write("\n\n".join(item_markdown(it) for it in items) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="text file, one sentence or paragraph per line (default stdin)")
    p.add_argument("--out", help="write the accented text here (default stdout)")
    p.add_argument("--review", help="write the words to decide, with their evidence, as Markdown")
    p.add_argument("--decisions", help="JSON list of decisions to apply (see above)")
    p.add_argument("--report", help="TSV of every word looked into and what happened to it")
    p.add_argument("--user-lexicon", default=os.path.join(ROOT, "lexicon", "lt-stress-fixes.json"))
    p.add_argument("--threshold", type=float, default=0.9, help="send words kirtis is less sure of (default 0.9)")
    p.add_argument("--vdu", action="store_true", help="also ask VDU Kirčiuoklis about ambiguous words")
    p.add_argument("--vdu-all", action="store_true", help="with --vdu, look up every word, not only ambiguous ones")
    p.add_argument("--no-liepa", action="store_true")
    p.add_argument("--no-evidence", action="store_true", help="skip LKŽ and Wiktionary")
    p.add_argument("--eval", help="TSV with id, plain, accented columns: compare against it")
    p.add_argument("--sample", type=int, help="with --eval, use this many random sentences")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    acc = Accentuator(a)
    if a.eval:
        return evaluate(a, acc)
    src = open(a.input, encoding="utf-8") if a.input else sys.stdin
    lines = [l.rstrip("\n") for l in src]
    results = acc.run([(str(n), l) for n, l in enumerate(lines) if l.strip()])
    out = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    for n, l in enumerate(lines):
        out.write((results[str(n)][1] if str(n) in results else l) + "\n")
    if a.report:
        write_report(a.report, results)
    if a.review:
        write_review(a.review, acc.items)


if __name__ == "__main__":
    main()
