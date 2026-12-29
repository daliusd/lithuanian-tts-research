# Lithuanian text-to-speech research · Lietuviška kalbos sintezė

**🎧 Our voice SAU in 20 sentences (in Lithuanian):** https://blogas.ffff.lt/posts/sau-lietuviskas-balsas/\
**🎧 Article with audio samples (in Lithuanian):** https://blogas.ffff.lt/posts/lietuviska-kalbos-sinteze/
The samples comparing the other engines are also in [`samples/`](samples).

A hands-on comparison of free Lithuanian TTS options, focused on the hardest part: **correct
stress (kirčiavimas)**. It includes the scripts to reproduce every sample on a plain CPU and a recipe for
**training new Lithuanian voices on a cloud GPU**.

*Lietuviškai:* išbandžiau visus man žinomus lietuviškos kalbos sintezės įrankius ir surašiau, kas veikia,
kaip pataisyti kirčiavimą ir kaip išmokyti savo balsą. Ieškau bendraminčių – žr. [straipsnį](https://blogas.ffff.lt/posts/lietuviska-kalbos-sinteze/).

## Findings

| | Quality | Offline | Commercial use | Obeys stress hints |
|---|---|---|---|---|
| **[Piper SAU](https://huggingface.co/daliusd/lt_LT-sau-medium)** | **our choice**; our own voice, trained with this repository on the SING corpus | ✅ | ✅ OpenRAIL-D | ✅ marks, via `synthesis/piper_accented.py` |
| Piper Ingutė | good, slightly mechanical | ✅ | ⚠️ OpenRAIL-D, but see below | ✅ marks, via `synthesis/piper_accented.py` |
| Piper Reginutė | good, slight Russian colouring | ✅ | ⚠️ CC BY 4.0, but see below | ✅ marks |
| Microsoft Leonas / Ona | good enough (Leonas > Ona) | ❌ | via Azure | ⚠️ ignores marks, **follows vowel doubling** |
| LIEPA (VU, 2015) | robotic joins, real timbre | ✅ | ✅? (BSD code) | – |
| SpeechT5 VoxPopuli LT | hobby quality | ✅ | ✅ MIT | – |

- **Commercial use of Reginutė and Ingutė is unclear.** Their own licences allow it, but both descend from Piper's
  English *lessac* voice, whose recordings were licensed for research only. Piper therefore leaves them out of its
  [commercial use list](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md). SAU's base voices
  (Polish *darkman*, Flemish *rdh*) are CC0.
- **Stress is the main problem.** [kirtis](https://github.com/Algiras/kirtis) marks stress with ~97% word
  accuracy using context (it tells *namõ* from *nãmo*). Its remaining errors go into
  [`lexicon/lt-stress-fixes.json`](lexicon/lt-stress-fixes.json); reported upstream as
  [kirtis#4](https://github.com/Algiras/kirtis/issues/4).
- **A CPU is enough for synthesis:** Piper makes ~34 s of speech in 3 s on a 2019 laptop.
  See [benchmarks](benchmarks/README.md).
- **Training data exists:** the LIEPA TTS corpus, 13.2 h across 4 speakers with stress-marked transcripts,
  CC BY 4.0. The SAU voice uses the [SING corpus](https://hdl.handle.net/20.500.11821/98) (CLARIN-LT) instead, 12.6 h from one
  speaker. See [training](training/README.md).

## Repository

| Folder | What's inside |
|---|---|
| [`samples/`](samples) | all MP3 samples from the article |
| [`synthesis/`](synthesis/README.md) | how to generate speech with each engine on a CPU, plus stress tools |
| [`training/`](training/README.md) | cloud-GPU recipe for fine-tuning Lithuanian Piper voices on LIEPA |
| [`benchmarks/`](benchmarks/README.md) | CPU timings |
| [`lexicon/`](lexicon) | stress corrections for kirtis (`--user-lexicon`) |
| [`texts/`](texts) | test texts, plain and stressed |

## Quick start: stressed Lithuanian speech, offline

```bash
uv venv .venv-piper && uv pip install --python .venv-piper "piper-tts>=1.9" onnx
bash synthesis/download_sau.sh      # the SAU voice from Hugging Face, into voices/
echo "Vakare jis grįžo namõ. Prie nãmo stovėjo medis." > t.txt
.venv-piper/bin/python synthesis/piper_accented.py voices/lt_LT-sau-medium.onnx t.txt out.wav --tune-circumflex
```

## Join

Interested in Lithuanian speech synthesis, accentuation or voice training? Open a
[discussion](https://github.com/daliusd/lithuanian-tts-research/discussions) or an issue. Help with
experiments, GPU time, listening tests and stress corrections is very welcome.

## Licence

Code: MIT. Audio samples, texts, voices and datasets belong to their authors. See [THIRD_PARTY.md](THIRD_PARTY.md).
All audio in this repository is synthetic (AI-generated).
