#!/usr/bin/env python3
"""Look words up in the Lietuvių kalbos žodynas (LKŽ, lkz.lt): accented headword and accent class.

  python training/lkz_lookup.py WORDS.txt OUT.json [--pause 1]

WORDS.txt: one headword (lemma) per line. For each, the script asks lkz.lt's word list for
matching entries (homonyms give several), then reads the start of each entry from its plain
article view: the accented headword, part of speech and accent classes with their sources, e.g.
"kliẽrikas sm. (1) DŽ, (3b) NdŽ" (DŽ is the standard dictionary of the modern language).

Output: {word: [{"id": ..., "head": "kliẽrikas", "text": first ~400 characters of the entry}]};
[] when LKŽ has no such headword. Every request is cached under OUT.json.cache/, and there is a
pause between requests: lkz.lt is a public service of the Institute of the Lithuanian Language.
"""
import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

BASE = "http://lkz.lt/"
UA = "Mozilla/5.0 (lithuanian-tts-research stress review)"


class Fetcher:
    def __init__(self, cache_dir, pause):
        self.cache_dir, self.pause, self.last = cache_dir, pause, 0.0
        os.makedirs(cache_dir, exist_ok=True)

    def get(self, path):
        cache = os.path.join(self.cache_dir, hashlib.sha1(path.encode()).hexdigest() + ".html")
        if os.path.exists(cache):
            return open(cache, encoding="utf-8").read()
        wait = self.last + self.pause - time.time()
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            try:
                body = urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": UA}),
                                              timeout=60).read().decode("utf-8", "replace")
                break
            except OSError as e:
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        self.last = time.time()
        with open(cache, "w", encoding="utf-8") as f:
            f.write(body)
        return body


def text_of(page):
    page = re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page))).strip()


def lookup(fetch, word):
    q = urllib.parse.urlencode({"txtZodis": word.lower(), "nrLn": -1, "nrLe": -1, "zdId": -1, "tstMode": 0})
    page = fetch.get("Zodziai.asp?" + q)
    out = []
    # ActStr('klierikas','klierikas','17147150','000','') : headword, ..., article id
    for m in re.finditer(r"ActStr\('([^']*)','([^']*)','(\d+)','(\d*)'", page):
        # non-ASCII headwords come back URL-encoded (%C5%BEmogus)
        head_plain, art = urllib.parse.unquote(m.group(1)), m.group(3)
        if head_plain.lower() != word.lower() or any(o["id"] == art for o in out):
            continue
        t = text_of(fetch.get("Straipsniui_be_spalvu.asp?id=" + art))
        t = re.sub(r"^.*?Perėjimas į straipsnį\s*", "", t)
        if t.startswith("Db klaida"):
            continue
        out.append({"id": art, "head": t.split(" ")[0], "text": t[:400]})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("words")
    p.add_argument("out")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between requests (default 1)")
    a = p.parse_args()
    words = [w.strip() for w in open(a.words, encoding="utf-8") if w.strip()]
    result = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {}
    fetch = Fetcher(a.out + ".cache", a.pause)
    todo = [w for w in dict.fromkeys(words) if w not in result]
    for n, w in enumerate(todo, 1):
        try:
            result[w] = lookup(fetch, w)
        except OSError as e:
            print(f"{w}: {e}", file=sys.stderr)
            continue
        if n % 50 == 0 or n == len(todo):
            tmp = a.out + ".tmp"
            json.dump(result, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
            os.replace(tmp, a.out)
            print(f"{n}/{len(todo)}", flush=True)
    print(f"{sum(bool(v) for v in result.values())} of {len(result)} found in LKŽ")


if __name__ == "__main__":
    main()
