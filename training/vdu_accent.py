#!/usr/bin/env python3
"""Second opinion on stress from VDU's Kirčiuoklis (kalbu.vdu.lt), for sing_review.py.

Kirčiuoklis is the dictionary-based accentuator of Vytautas Magnus University's Centre of
Computational Linguistics, independent of kirtis. Its web page sends text to a WordPress AJAX
action; this script does the same, politely: whole sentences in batches of at most 4,500
characters (the page allows 5,000), a pause between requests, and every batch cached on disk so
a rerun only fetches what is missing. Please keep the pause; it is a public university service.

  python training/vdu_accent.py SAU/metadata.csv data/sing/sau/vdu.json

Output: {sentence id: [[char offset, word, accented, accent type], ...]}. Accent type is ONE
(one stress for this spelling), MULTIPLE_MEANING / MULTIPLE_VARIANT (homograph: the form shown is
only Kirčiuoklis's default) or NONE (unknown word).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sing_review import read_metadata  # noqa: E402

PAGE = "https://kalbu.vdu.lt/mokymosi-priemones/kirciuoklis/"
AJAX = "https://kalbu.vdu.lt/wp-admin/admin-ajax.php"
UA = "Mozilla/5.0 (lithuanian-tts-research stress review)"
MAX_CHARS = 4500


def nonce():
    html = urllib.request.urlopen(urllib.request.Request(PAGE, headers={"User-Agent": UA}), timeout=60).read()
    m = re.search(rb'"NONCE":"([^"]+)"', html)
    if not m:
        sys.exit("could not find the page nonce; the site may have changed")
    return m.group(1).decode()


def accent(text, token):
    data = urllib.parse.urlencode({"action": "text_accents", "nonce": token, "body": text}).encode()
    req = urllib.request.Request(AJAX, data=data, headers={"User-Agent": UA})
    reply = json.loads(urllib.request.urlopen(req, timeout=120).read())
    return [p for items in json.loads(reply["message"]) for p in items]


def batches(sentences):
    batch, size = [], 0
    for uid, text in sentences:
        text = text.replace("\n", " ")
        if batch and size + len(text) + 1 > MAX_CHARS:
            yield batch
            batch, size = [], 0
        batch.append((uid, text))
        size += len(text) + 1
    if batch:
        yield batch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metadata")
    p.add_argument("out")
    p.add_argument("--pause", type=float, default=2.0, help="seconds between requests (default 2)")
    a = p.parse_args()

    cache_dir = a.out + ".cache"
    os.makedirs(cache_dir, exist_ok=True)
    todo = list(batches(read_metadata(a.metadata)))
    token = None
    result = {}
    for n, batch in enumerate(todo, 1):
        body = "\n".join(t for _, t in batch)
        cache = os.path.join(cache_dir, hashlib.sha1(body.encode()).hexdigest() + ".json")
        if os.path.exists(cache):
            parts = json.load(open(cache, encoding="utf-8"))
        else:
            token = token or nonce()
            parts = accent(body, token)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(parts, f, ensure_ascii=False)
            print(f"batch {n}/{len(todo)} fetched", flush=True)
            time.sleep(a.pause)
        if "".join(p["string"] for p in parts) != body:
            sys.exit(f"batch {n}: reply does not reproduce the input text; aborting")
        # walk the reply, splitting it back into sentences on the newlines we joined them with
        i, offset = 0, 0
        result[batch[0][0]] = []
        for part in parts:
            s = part["string"]
            if part["type"] == "WORD":
                result[batch[i][0]].append([offset, s, part.get("accented", s), part.get("accentType", "NONE")])
            for ch in s:
                if ch == "\n":
                    i, offset = i + 1, 0
                    result[batch[i][0]] = []
                else:
                    offset += 1
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"{len(result)} sentences -> {a.out}")


if __name__ == "__main__":
    main()
