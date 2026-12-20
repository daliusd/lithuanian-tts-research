# Generating Lithuanian speech on a CPU

Every sample in [`docs/samples`](../docs/samples) was made with the commands below on a 2019 laptop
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

## 2. Piper: Reginutė and Ingutė (best offline quality)

```bash
uv venv .venv-piper && uv pip install --python .venv-piper "piper-tts>=1.9" pyarrow huggingface_hub
# voices: https://huggingface.co/rhasspy/piper-voices/tree/main/lt/lt_LT
.venv-piper/bin/python synthesis/piper_accented.py lt_LT-ingute-medium.onnx \
    texts/mazasis-princas.accented.txt out.wav
```

`piper_accented.py` makes Piper **obey stress marks in the text** (`namõ`, `kar̃tas`, `tabletès`).
Marked words override the voice's stress dictionary. `--lexicon fixes.tsv` (`plain<TAB>accented`) applies
fixes everywhere, `--show` prints the phonemes, and `--deterministic` removes sampling noise for A/B tests.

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
