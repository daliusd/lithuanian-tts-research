# Lithuanian text-to-speech research · Lietuviška kalbos sintezė

**🎧 Article with audio samples:** https://daliusd.github.io/lithuanian-tts-research/ ([English](https://daliusd.github.io/lithuanian-tts-research/en.html))

A hands-on comparison of free Lithuanian TTS options, focused on the hardest part: **correct
stress (kirčiavimas)**. It includes the scripts to reproduce every sample on a plain CPU and a recipe for
**training new Lithuanian voices on a cloud GPU**.

*Lietuviškai:* išbandžiau visus man žinomus lietuviškos kalbos sintezės įrankius ir surašiau, kas veikia,
kaip pataisyti kirčiavimą ir kaip išmokyti savo balsą. Ieškau bendraminčių – žr. [straipsnį](https://daliusd.github.io/lithuanian-tts-research/).

## Findings

| | Quality | Offline | Commercial use | Obeys stress hints |
|---|---|---|---|---|
| **Piper Ingutė** | best of the free options, slightly mechanical | ✅ | ✅ OpenRAIL-D | ✅ marks, via `synthesis/piper_accented.py` |
| Piper Reginutė | good, slight Russian colouring | ✅ | ✅ CC BY 4.0 | ✅ marks |
| Microsoft Leonas / Ona | good enough (Leonas > Ona) | ❌ | via Azure | ⚠️ ignores marks, **follows vowel doubling** |
| LIEPA (VU, 2015) | robotic joins, real timbre | ✅ | ✅? (BSD code) | – |
| SpeechT5 VoxPopuli LT | hobby quality | ✅ | ✅ MIT | – |

- **Stress is the main problem.** [kirtis](https://github.com/Algiras/kirtis) marks stress with ~97% word
  accuracy using context (it tells *namõ* from *nãmo*). Its remaining errors go into
  [`lexicon/lt-stress-fixes.json`](lexicon/lt-stress-fixes.json); reported upstream as
  [kirtis#4](https://github.com/Algiras/kirtis/issues/4).
- **A CPU is enough for synthesis:** Piper makes ~34 s of speech in 3 s on a 2019 laptop.
  See [benchmarks](benchmarks/README.md).
- **Training data exists:** the LIEPA TTS corpus, 13.2 h across 4 speakers with stress-marked transcripts,
  CC BY 4.0. See [training](training/README.md).

## Repository

| Folder | What's inside |
|---|---|
| [`docs/`](docs) | the article (GitHub Pages) and all MP3 samples |
| [`synthesis/`](synthesis/README.md) | how to generate speech with each engine on a CPU, plus stress tools |
| [`training/`](training/README.md) | cloud-GPU recipe for fine-tuning Lithuanian Piper voices on LIEPA |
| [`benchmarks/`](benchmarks/README.md) | CPU timings |
| [`lexicon/`](lexicon) | stress corrections for kirtis (`--user-lexicon`) |
| [`texts/`](texts) | test texts, plain and stressed |

## Quick start: stressed Lithuanian speech, offline

```bash
uv venv .venv-piper && uv pip install --python .venv-piper "piper-tts>=1.9"
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/lt/lt_LT/ingute/medium/lt_LT-ingute-medium.onnx
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/lt/lt_LT/ingute/medium/lt_LT-ingute-medium.onnx.json
echo "Vakare jis grįžo namõ. Prie nãmo stovėjo medis." > t.txt
.venv-piper/bin/python synthesis/piper_accented.py lt_LT-ingute-medium.onnx t.txt out.wav
```

## Join

Interested in Lithuanian speech synthesis, accentuation or voice training? Open a
[discussion](https://github.com/daliusd/lithuanian-tts-research/discussions) or an issue. Help with
experiments, GPU time, listening tests and stress corrections is very welcome.

## Licence

Code: MIT. Audio samples, texts, voices and datasets belong to their authors. See [THIRD_PARTY.md](THIRD_PARTY.md).
All audio in this repository is synthetic (AI-generated).
