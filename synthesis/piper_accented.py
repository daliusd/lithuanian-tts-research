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
                         [--deterministic] [--noise-w X] [--length-scale X] [--show]
                         [--tune-circumflex]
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


def letter_groups(plain: str):
    """Vowel runs of a word's spelling: vaikai -> ["ai", "ai"]."""
    return re.findall(r"[aąeęėiįyouųū]+", plain.lower())


def ipa_group_index(plain: str, ipa: str, letter_index: int):
    """IPA vowel group that holds the spelling's vowel group `letter_index`.

    espeak-ng splits some diphthongs ending in i into two groups joined by j
    (vaikai -> vaːjɪkai, laiką -> laːjɪkaː), so counting letters points one group
    too early after each split. Walk both sequences and let a vowel run take two
    IPA groups where espeak wrote "...j" between them. A soft-sign i before a vowel
    (asociacija -> asoːtsʲijatsʲɪja) is split the same way; there the accent belongs to
    the second part. None if the two can't be matched."""
    letters = letter_groups(plain)
    clean = "".join(c for c in ipa if c not in pl.STRESS_MARKS)
    starts = pl.ipa_vowel_groups(clean)
    extra = len(starts) - len(letters)
    if extra == 0:
        return letter_index
    g, first = 0, []
    for lg in letters:
        if (extra > 0 and len(lg) > 1 and g + 1 < len(starts)
                and "j" in clean[starts[g]:starts[g + 1]]):
            soft = lg[0] == "i" and lg[1] != "e"  # ia, iu, io... (not the diphthong ie)
            first.append(g + 1 if soft else g)
            g += 2
            extra -= 1
        else:
            first.append(g)
            g += 1
    if extra != 0 or g != len(starts):
        return None
    return first[letter_index]


# --tune-circumflex, chosen by ear on lt_sau e518 and confirmed on the final e849.
# The voice says klaũsė "listened" like kláusė "asked" and clips the end of kalbą̃.
SYLLABIC = "\u0329"  # espeak writes l̩ for a hard l; much of the glide into the vowel falls on this mark
# aũ, aĩ, eĩ inside a word. Not at the end: angelaĩ got worse
CIRC_DIPHTHONG = re.compile(f"{pl.CIRCUMFLEX}([^aeiouɪ{pl.STRESS_MARKS}]*[ae])([iuɪ])(?=.)(?![ː{SYLLABIC}])")
LATE_CIRC = re.compile(f"({SYLLABIC}?)([ae]){pl.CIRCUMFLEX}([iuɪ])")
# am̃, il̃, eñ, ar̃... inside a word: sam̃dinius sounded like an acute sámdinius. Only the lengths change;
# moving the accent as well sounded worse
_V, _SOFT = "".join(pl.IPA_VOWELS), f"ʲ{SYLLABIC}"
CIRC_SONORANT = re.compile(f"{pl.CIRCUMFLEX}[^{_V}{pl.STRESS_MARKS} ]*([{_V}])([lɭmnŋr][{_SOFT}]*)"
                           f"(?=[^{_V}{_SOFT}ːj\\s,.;:!?$])")
FINAL_NASAL = re.compile(f"{pl.CIRCUMFLEX}[^aeiouɪ{pl.STRESS_MARKS} ]*(aː)(?=[ ,.;:!?$]|$)")


def duration_factors(phonemes: str):
    """How much longer to hold each phoneme: the second vowel of a circumflex diphthong (whose
    accent CIRC_DIPHTHONG has moved there), l m n r after a circumflex vowel, and a stressed final ą̃;
    the first vowel gets shorter."""
    f = [1.0] * len(phonemes)
    for m in CIRC_SONORANT.finditer(phonemes):
        for g, x in ((1, 0.6), (2, 1.8)):
            for i in range(*m.span(g)):
                f[i] = x
    for m in LATE_CIRC.finditer(phonemes):
        for g, x in ((1, 0.5), (2, 0.5), (3, 2.0)):
            for i in range(*m.span(g)):
                f[i] = x
    for m in FINAL_NASAL.finditer(phonemes):
        for i in range(*m.span(1)):
            f[i] = 2.5
    return f


def add_duration_control(voice, model_path):
    """Give the model a dur_scale input: a factor on the length of every phoneme id."""
    import numpy as np
    import onnx
    import onnxruntime

    model = onnx.load(model_path)
    g = model.graph
    i = next(i for i, n in enumerate(g.node) if n.op_type == "Ceil")  # lengths in frames, before rounding up
    g.node.insert(i, onnx.helper.make_node("Mul", [g.node[i].input[0], "dur_scale"], ["w_scaled"]))
    g.node[i + 1].input[0] = "w_scaled"
    g.input.append(onnx.helper.make_tensor_value_info("dur_scale", onnx.TensorProto.FLOAT, [1, 1, None]))
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    symbol = {ids[0]: ph for ph, ids in voice.config.phoneme_id_map.items() if len(ids) == 1}
    pad = voice.config.phoneme_id_map["_"][0]

    class Session:
        def run(self, outputs, args, *rest):
            ids = args["input"][0].tolist()
            where = [k for k, x in enumerate(ids) if x != pad]
            factors = np.ones(len(ids), np.float32)
            for k, x in zip(where, duration_factors("".join(symbol.get(ids[k], "?") for k in where))):
                factors[k] = x
                if k + 1 < len(ids) and ids[k + 1] == pad:  # the blank after a phoneme belongs to it
                    factors[k + 1] = x
            return session.run(outputs, {**args, "dur_scale": factors[None, None]}, *rest)

    voice.session = Session()


class AccentAwarePhonemizer(pl.LithuanianPhonemizer):
    def __init__(self, *a, lexicon=None, show=False, tune=False, **kw):
        super().__init__(*a, **kw)
        self.tune = tune
        self.lexicon = lexicon or {}
        self.show = show
        self.unaligned = 0  # marked words whose syllables could not be matched to the IPA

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
                g = ipa_group_index(word, ipa, forced[0])
                if g is None:
                    self.unaligned += 1
                    clean = "".join(c for c in ipa if c not in pl.STRESS_MARKS)
                    print(f"  ! {token}: spelling has {n_groups} vowel groups, "
                          f"IPA '{clean}' differs - check the result", file=sys.stderr)
                    g = forced[0]
                ipa = pl.place_accent(ipa, g, forced[1])
            if self.tune:
                ipa = CIRC_DIPHTHONG.sub(rf"\1{pl.CIRCUMFLEX}\2", ipa)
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
    # 0.5 / 1.1 chosen by ear on lt_sau e179: at Piper's 0.8 / 1.0, sentence-final
    # unstressed endings (válgydavo kū̃čią.) often came out clipped
    ap.add_argument("--noise-w", type=float, default=0.5,
                    help="duration noise (default 0.5, Piper's is 0.8); lower gives steadier sound lengths")
    ap.add_argument("--length-scale", type=float, default=1.1,
                    help="speaking pace (default 1.1, Piper's is 1.0); above 1 is slower")
    ap.add_argument("--tune-circumflex", action="store_true",
                    help="put the weight of aũ, aĩ, eĩ inside a word on the second vowel, that of am̃, il̃, eñ, ar̃ "
                         "on the consonant, and hold a stressed final ą̃ longer; tuned by ear on lt_sau only (needs the onnx package)")
    a = ap.parse_args()
    voice = PiperVoice.load(a.model)
    voice._lithuanian_phonemizer = AccentAwarePhonemizer(
        espeak_data_dir=voice.espeak_data_dir, lexicon=load_lexicon(a.lexicon), show=a.show,
        tune=a.tune_circumflex)
    if a.tune_circumflex:
        add_duration_control(voice, a.model)
    cfg = SynthesisConfig(normalize_audio=False,
                          noise_scale=0.0 if a.deterministic else 0.667,
                          noise_w_scale=0.0 if a.deterministic else a.noise_w,
                          length_scale=a.length_scale)
    text = unicodedata.normalize("NFC", open(a.text, encoding="utf-8").read())
    with wave.open(a.out, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
