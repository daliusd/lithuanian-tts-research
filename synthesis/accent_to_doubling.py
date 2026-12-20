"""Turn kirtis stress marks into vowel-doubling hints for engines that ignore marks (edge-tts/Azure).
Only multi-syllable words are changed; the marked vowel is doubled (for a tilde on l/m/n/r,
the preceding vowel is doubled). Marks are then removed."""
import sys, re, unicodedata as u
LONG_ONLY = len(sys.argv) > 2 and sys.argv[2] == "long"
ACC = {"\u0301", "\u0303"} if LONG_ONLY else {"\u0300", "\u0301", "\u0303"}
V = set("aąeęėiįyouųūAĄEĘĖIĮYOUŲŪ")
def word(w):
    letters = []
    for ch in u.normalize("NFD", w):
        if u.combining(ch) and letters:
            b, a = letters[-1]
            if ch in ACC: letters[-1] = (b, True)
            elif ch in "\u0300\u0301\u0303": pass
            else: letters[-1] = (u.normalize("NFC", b + ch), a)
        else:
            letters.append((ch, False))
    groups, prev = 0, False
    for l, _ in letters:
        isv = l in V; groups += isv and not prev; prev = isv
    out = [l for l, _ in letters]
    if groups >= 2:
        for i, (l, a) in enumerate(letters):
            if a:
                j = i
                if l not in V:  # tilde on sonorant: use preceding vowel
                    j = i - 1
                    while j >= 0 and letters[j][0] not in V: j -= 1
                if j >= 0: out[j] = out[j] + out[j].lower()
                break
    return "".join(out)
text = open(sys.argv[1], encoding="utf-8").read()
print(re.sub(r"\w[\w\u0300-\u036f]*", lambda m: word(m.group()), u.normalize("NFC", text)), end="")
