#!/usr/bin/env python3
"""Accented Lithuanian place names from Lithuanian Wikipedia's settlement infoboxes.

  python training/wiki_places.py OUT.json [--pause 1]

Settlement articles on lt.wikipedia.org carry {{Vietovardis|k=CLASS|nom|gen|dat|acc|ins|loc|š=YEAR}},
the accentuation from the official dictionary of Lithuanian settlement names, e.g.
{{Vietovardis|k=1|Dùmsiai|Dùmsių|Dùmsiams|Dùmsius|Dùmsiais|Dùmsiuose|š=2002}}.
This script lists every page using the template through the MediaWiki API, reads the pages 50 at a
time, and writes {plain lowercase form: [{"form": accented, "class": k, "title": page}]}, so an
inflected word in a sentence (Dumsių) is found directly. Requests are paced and cached in
OUT.json.cache/. Wikipedia text is CC BY-SA.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request

API = "https://lt.wikipedia.org/w/api.php"
UA = "lithuanian-tts-research/0.1 (stress review of a TTS corpus; low-rate, cached)"
ACCENTS = "̀́̃"


class Api:
    def __init__(self, cache_dir, pause):
        self.cache_dir, self.pause, self.last = cache_dir, pause, 0.0
        os.makedirs(cache_dir, exist_ok=True)

    def get(self, **params):
        params.update(format="json", formatversion=2, maxlag=5)
        url = API + "?" + urllib.parse.urlencode(params)
        cache = os.path.join(self.cache_dir, hashlib.sha1(url.encode()).hexdigest() + ".json")
        if os.path.exists(cache):
            return json.load(open(cache, encoding="utf-8"))
        for attempt in range(5):
            wait = self.last + self.pause - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                body = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()
                data = json.loads(body)
                if data.get("error", {}).get("code") == "maxlag":
                    time.sleep(10)
                    continue
                break
            except (OSError, ValueError):
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"failed: {url}")
        json.dump(data, open(cache, "w", encoding="utf-8"))
        return data


def plain(s):
    s = unicodedata.normalize("NFD", s.lower())
    return unicodedata.normalize("NFC", "".join(c for c in s if c not in ACCENTS))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--pause", type=float, default=1.0)
    a = p.parse_args()
    api = Api(a.out + ".cache", a.pause)

    titles, cont = [], {}
    while True:
        d = api.get(action="query", list="embeddedin", eititle="Šablonas:Vietovardis", eilimit=500,
                    einamespace=0, **cont)
        titles += [x["title"] for x in d["query"]["embeddedin"]]
        if "continue" not in d:
            break
        cont = {"eicontinue": d["continue"]["eicontinue"]}
    print(f"{len(titles)} pages use the template")

    forms = collections.defaultdict(list)
    seen = set()
    for i in range(0, len(titles), 50):
        d = api.get(action="query", prop="revisions", rvprop="content", rvslots="main",
                    titles="|".join(titles[i:i + 50]))
        for page in d["query"]["pages"]:
            text = page.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("content", "")
            for m in re.finditer(r"\{\{\s*Vietovardis\s*\|([^{}]*)\}\}", text):
                parts = [x.strip() for x in m.group(1).split("|")]
                k = next((x[2:] for x in parts if x.startswith("k=")), "")
                for f in (x for x in parts if x and "=" not in x):
                    key = (plain(f), f, page["title"])
                    if key not in seen:
                        seen.add(key)
                        forms[plain(f)].append({"form": unicodedata.normalize("NFC", f), "class": k,
                                                "title": page["title"]})
        if (i // 50) % 20 == 0:
            print(f"  {min(i + 50, len(titles))}/{len(titles)}", flush=True)
    json.dump(forms, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {a.out}: {len(forms)} distinct forms")


if __name__ == "__main__":
    main()
