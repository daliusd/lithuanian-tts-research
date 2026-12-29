# Generating Lithuanian speech on a CPU

Every sample in [`samples`](../samples) was made with the commands below on a 2019 laptop
CPU (Intel i7-8569U, 4 cores). No GPU is needed. Each engine gets its own virtual environment because
their dependencies conflict. [uv](https://docs.astral.sh/uv/) keeps that painless.

## 1. Stress (accentuation) with kirtis

[kirtis](https://github.com/Algiras/kirtis) (MIT) adds Lithuanian stress marks using the sentence
context. It isn't on PyPI, so install it from GitHub. It needs PyTorch ≥ 2.1. On Intel Macs PyTorch stops
at 2.2, so pin the versions as shown.

```bash
git clone https://github.com/Algiras/kirtis
uv venv .venv-kirtis
uv pip install --python .venv-kirtis "./kirtis[neural,corpus]" "torch==2.2.2" "transformers==4.46.3" "numpy<2" "onnxruntime<1.20" "pyarrow<16"
.venv-kirtis/bin/kirtis corpus-build --download        # 328k-word lexicon, ~2 min, once
.venv-kirtis/bin/kirtis accent --mode ensemble --user-lexicon lexicon/lt-stress-fixes.json \
    --file texts/mazasis-princas.txt > texts/mazasis-princas.accented.txt
```

`lexicon/lt-stress-fixes.json` holds corrections for words kirtis gets wrong
(see [Algiras/kirtis#4](https://github.com/Algiras/kirtis/issues/4)). Add to it whenever you hear a wrong stress.
[`lexicon/README.md`](../lexicon/README.md) says what counts as evidence and how fixes go upstream to kirtis.

### Second opinions: Liepa, VDU and dictionaries

[`accent.py`](accent.py) runs kirtis and also asks LIEPA's stress engine
([phonology_engine](https://github.com/aleksas/phonology_engine), BSD), and with `--vdu`, VDU's
Kirčiuoklis. Each lists the possible stressed forms of a word with their grammatical readings. The
script looks into a word only when the tools disagree, or when kirtis is unsure (or marks the word
`ambiguous`) and lists more than one form. For those words it fetches the LKŽ entries and Wiktionary inflection tables and writes
them to a review file. Someone (you, or an agent following [`AGENTS.md`](../AGENTS.md)) decides each
word from those sources, quoting the source. The script applies a decision only if the quote shows
the chosen form.

```bash
bash synthesis/liepa/build_phonology_engine.sh     # once; builds Liepa's engine for macOS/Linux
.venv-kirtis/bin/python synthesis/accent.py texts/test-sentences.txt --review review.md --out /dev/null
.venv-kirtis/bin/python synthesis/accent.py texts/test-sentences.txt \
    --decisions texts/test-sentences.decisions.json --out texts/test-sentences.accented.txt
```

Engine disagreements flag about 5% of words, yet they hold two thirds of kirtis's errors (134 of 204
on 1,500 SAU sentences, where kirtis is 81% right on them against 98.45% overall). Deciding from
memory made things worse: an LLM misremembered accent classes (*rìmtas*, *Miẽlas*, *žmõgų*), while
Wiktionary has *žmógų* and both *rim̃tas* and *rìmtas*.

## 2. Piper: SAU, Ingutė and Reginutė (best offline quality)

```bash
uv venv .venv-piper && uv pip install --python .venv-piper "piper-tts>=1.9" onnx pyarrow huggingface_hub
# SAU, our own voice: https://huggingface.co/daliusd/lt_LT-sau-medium
bash synthesis/download_sau.sh                         # into voices/, which is not in git
.venv-piper/bin/python synthesis/piper_accented.py voices/lt_LT-sau-medium.onnx \
    texts/mazasis-princas.accented.txt out.wav --tune-circumflex
# Ingutė and Reginutė: https://huggingface.co/rhasspy/piper-voices/tree/main/lt/lt_LT
.venv-piper/bin/python synthesis/piper_accented.py lt_LT-ingute-medium.onnx \
    texts/mazasis-princas.accented.txt out.wav
```

`piper_accented.py` makes Piper **obey stress marks in the text** (`namõ`, `kar̃tas`, `tabletès`).
Marked words override the voice's stress dictionary. `--lexicon fixes.tsv` (`plain<TAB>accented`) applies
fixes everywhere, `--show` prints the phonemes, and `--deterministic` removes sampling noise for A/B tests.

It speaks with less duration noise and a little slower than Piper's defaults: `--noise-w 0.5
--length-scale 1.1` instead of 0.8 and 1.0. At Piper's settings the SAU voice often clipped
unstressed sentence-final endings (*válgydavo kū̃čią.*); the new values were chosen by ear. Pass
`--noise-w 0.8 --length-scale 1` for Piper's own behaviour, as in the article's samples.

`--tune-circumflex` (off by default, needs `pip install onnx`) works around two faults of the SAU voice, heard in
[`texts/homograph-sentences.txt`](../texts/homograph-sentences.txt): *klaũsė* "listened" sounded like *kláusė* "asked", and the end of
*kalbą̃* was clipped. It moves the accent of *aũ, aĩ, eĩ* inside a word to the second vowel, shortens the first and doubles the
second, and holds a stressed final *ą̃* 2.5 times longer. Word-final *-aĩ* is left alone, because *angelaĩ* got worse. The
values were chosen by ear on lt_sau epoch 518 and confirmed on the final voice (epoch 849); other voices are untested.

It also covers a circumflex on *l, m, n, r* inside a word: *sam̃dinius* sounded like an acute *sámdinius*. The vowel is held 0.6
times as long and the consonant 1.8 times, and the accent stays where it is, because moving it sounded worse. Chosen by ear on
the final voice, with *sam̃dinius, vil̃kas, peñktą, kar̃tą*, and confirmed on the homograph sentences (*kal̃ba, giñti, var̃nas*).

## 3. Microsoft Ona / Leonas (edge-tts)

```bash
python3 synthesis/accent_to_doubling.py texts/mazasis-princas.accented.txt long > doubled.txt
uvx edge-tts --voice lt-LT-LeonasNeural --file doubled.txt --write-media out.mp3
```

These voices **ignore** stress marks but follow **vowel doubling** (`namoo`, `naamo`).
`accent_to_doubling.py` converts kirtis output: `long` doubles only long stressed vowels, and no argument
doubles all of them. edge-tts uses an unofficial endpoint, so for commercial work use the same voices through Azure Speech.

## 4. Ingutė on sherpa-onnx (the Android engine)

```bash
uv venv .venv-sherpa && uv pip install --python .venv-sherpa "sherpa-onnx<1.14" soundfile
# model: https://huggingface.co/csukuangfj/vits-piper-lt_LT-ingute-medium (remove the .onnx.json)
# stress/"s" fix: tokens.txt + lt_dict from https://huggingface.co/RobertasTa/android-lt
.venv-sherpa/bin/python synthesis/sherpa_tts.py MODEL_DIR texts/mazasis-princas.txt out.wav
```

## 5. LIEPA (Vilnius University, 2015; unit selection)

```bash
git clone https://github.com/aleksas/laba-diena-tts
bash synthesis/liepa/build.sh laba-diena-tts
# voices: programos/ from https://rastija.lt/liepa_atnaujinimai/SintezesVariklis_LIEPAprojektas.zip
iconv -f UTF-8 -t CP1257 texts/mazasis-princas.txt > /tmp/text.cp1257.txt
cd programos && ../synthesis/liepa/liepa_say ./Regina/ /tmp/text.cp1257.txt out.wav
```

## 6. SpeechT5 (for comparison only)

```bash
uv venv .venv-t5 && uv pip install --python .venv-t5 "torch==2.2.2" "transformers==4.46.3" "numpy<2" "pyarrow<16" sentencepiece soundfile
# x-vectors: https://huggingface.co/api/datasets/Matthijs/cmu-arctic-xvectors/parquet/default/validation/0.parquet
.venv-t5/bin/python synthesis/speecht5_tts.py Arch10/speecht5_tts_voxpopuli_lt texts/mazasis-princas.txt validation.parquet out.wav
```
