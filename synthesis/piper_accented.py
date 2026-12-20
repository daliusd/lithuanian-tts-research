"""Piper (Reginutė / Ingutė) with user-controlled Lithuanian stress.

Write the stress straight into the text with the standard Lithuanian marks
(combining characters after the letter):
    U+0300 grave  (trumpinis, short)      ->  à
    U+0301 acute  (tvirtapradė)           ->  á
    U+0303 tilde  (tvirtagalė)            ->  ã, also on l m n r: kar̃tas
Marked words override the voice's stress dictionary for that occurrence;
unmarked words keep the dictionary's choice. An optional TSV lexicon
(plain<TAB>accented) applies a fix everywhere, e.g. "namo<TAB>namõ".

usage: piper_accented.py MODEL.onnx TEXT.txt OUT.wav [--lexicon fixes.tsv]
                         [--deterministic] [--show]
"""
import argparse
import re
import sys
import unicodedata
import wave

from piper_tts import PiperVoice, SynthesisConfig
from piper_tts import phonemize_lithuanian as pl

# Lithuanian stress marks in text -> Piper's IPA accent symbols
ACCENTS = {"\u0300": pl.GRAVE, "\u0301": pl.ACUTE, "\u0303": pl.CIRCUMFLEX}
VOWELS = set("aąeęėiįyouųū")
SONORANTS = set("lmnr")


def split_letters(token: str):
    """NFD token -> [(letter_nfc, accent_char_or_None)]"""
    out = []
    for ch in unicodedata.normalize("NFD", token):
        if unicodedata.combining(ch):
            if not out:
                continue
            base, acc = out[-1]
            if ch in ACCENTS:
                out[-1] = (base, ch)
            else:
                out[-1] = (unicodedata.normalize("NFC", base + ch), acc)
        else:
            out.append((ch, None))
    return out


def ortho_accent(token: str):
    """Return (plain_token, (vowel_group_index, ipa_mark) or None, n_groups)."""
    letters = split_letters(token)
    plain = "".join(l for l, _ in letters)
    group, idx, prev_vowel, found = -1, None, False, None
    for l, acc in letters:
        is_v = l.lower() in VOWELS
        if is_v and not prev_vowel:
            group += 1
        prev_vowel = is_v
        if acc and found is None:
            if is_v or l.lower() in SONORANTS:
                found = (max(group, 0), ACCENTS[acc])
    return plain, found, group + 1


class AccentAwarePhonemizer(pl.LithuanianPhonemizer):
    def __init__(self, *a, lexicon=None, show=False, **kw):
        super().__init__(*a, **kw)
        self.lexicon = lexicon or {}
        self.show = show

    def phonemize_sentence(self, sentence: str) -> str:
        pieces = []
        for token in sentence.split():
            plain_tok, forced, n_groups = ortho_accent(token)
            word = pl._WORD_CLEAN.sub("", plain_tok)
            punct = "".join(c for c in plain_tok if c in pl._KEEP_PUNCT)
            if not word:
                if punct and pieces:
                    pieces[-1] += punct
                continue
            if forced is None and word.lower() in self.lexicon:
                _, forced, n_groups = ortho_accent(self.lexicon[word.lower()])
            ipa = self.phonemize_word(word)
            if forced is not None:
                clean = "".join(c for c in ipa if c not in pl.STRESS_MARKS)
                if len(pl.ipa_vowel_groups(clean)) != n_groups:
                    print(f"  ! {token}: spelling has {n_groups} vowel groups, "
                          f"IPA '{clean}' differs - check the result", file=sys.stderr)
                ipa = pl.place_accent(ipa, forced[0], forced[1])
            if self.show:
                print(f"  {token:<18} {ipa}{'   <- forced' if forced else ''}")
            pieces.append(ipa + punct)
        return " ".join(pieces)


def load_lexicon(path):
    lex = {}
    if path:
        for line in open(path, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                plain, accented = line.rstrip("\n").split("\t")[:2]
                lex[plain.strip().lower()] = unicodedata.normalize("NFC", accented.strip())
    return lex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("text"); ap.add_argument("out")
    ap.add_argument("--lexicon"); ap.add_argument("--show", action="store_true")
    ap.add_argument("--deterministic", action="store_true",
                    help="no sampling noise, so A/B runs differ only by the stress")
    a = ap.parse_args()
    voice = PiperVoice.load(a.model)
    voice._lithuanian_phonemizer = AccentAwarePhonemizer(
        espeak_data_dir=voice.espeak_data_dir, lexicon=load_lexicon(a.lexicon), show=a.show)
    cfg = SynthesisConfig(normalize_audio=False,
                          noise_scale=0.0 if a.deterministic else 0.667,
                          noise_w_scale=0.0 if a.deterministic else 0.8)
    text = unicodedata.normalize("NFC", open(a.text, encoding="utf-8").read())
    with wave.open(a.out, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
