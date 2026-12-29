# Training Lithuanian Piper voices (cloud GPU)

Synthesis runs fine on a CPU (see [../benchmarks](../benchmarks/README.md)); **training needs a GPU**.
This folder is the recipe for training our own Lithuanian voices on a rented cloud GPU or any
Linux machine with an NVIDIA card.

> Status: the data preparation is tested on CPU. The GPU steps have **not been run yet**.
> They follow Piper's own training guide (piper1-gpl, Piper 1.9). Expect to fix small things on
> the first run; please open an issue or PR when you do.

## Data: the LIEPA TTS corpus

[`meldynamics/liepa-tts`](https://huggingface.co/datasets/meldynamics/liepa-tts) is Vilnius
University's LIEPA studio corpus: **20,180 clips, 13.2 h, CC BY 4.0** (commercial use allowed with attribution).

| Voice | Gender, age | Clips | Hours (approx.) |
|---|---|---|---|
| Aistė | female, 22–24 | 5,019 | 3.6 |
| Edvardas | male, 23–25 | 5,018 | 3.2 |
| Regina | female, 64–66 | 5,124 | 3.0 |
| Vladas | male, 64–66 | 5,019 | 3.4 |

Each clip comes with a corrected transcript **and stress-marked text**. `prepare_liepa.py` turns the
stress marks into Piper phonemes with the three Lithuanian pitch accents (ˈ acute, ˌ circumflex,
ˋ short), so the trained voice follows stress marks written into the input text. That's the main fix
for wrong accentuation (see the article).

About 3 h per speaker is enough to **fine-tune** an existing voice, not to train one from scratch.

## Data: one SING speaker (CLARIN-LT)

SING has more audio per speaker than LIEPA: speaker SAU has 9,907 studio sentences, about 14 h.
Its transcripts carry no stress marks, so they go through the stress review first
(`sing_review.py`, `sing_prosody.py`, dictionary and Wikipedia checks, the listening page).
`sing_review.py apply` writes `accented.reviewed.tsv`; `prepare_sing.py` turns that into Piper data.

```bash
python training/sing_review.py apply data/sing/sau --follow-audio 3 --exclude-conflicts 1.5
python training/prepare_sing.py data/sing/sau/accented.reviewed.tsv data/sing/sau/wavs \
    --textgrids SING/sau --out data/sau
# SAU: 9,811 clips, 12.6 h after trimming silence; 50 sentences held out for listening
# (data/sau/holdout.csv), 24 clips over 20 s dropped, 22 left out by --exclude-conflicts
bash training/train.sh lt_sau data/sau <base>.ckpt 800 32   # 10-15 h -> 650-850 epochs
```

**Backup:** `data/` is not in git. The stress review of SAU and the text the voice was trained on are backed up in a private
repository, [lithuanian-tts-data](https://github.com/daliusd/lithuanian-tts-data) (maintainer only, because it contains SING's
sentences). Clone it next to this one, then run `bash sync.sh restore` there to get the files, or `bash sync.sh save` after
changing the review. The recordings are not in it: download SING for those.

**Licence:** NewGenLTU OpenRAIL-D v1.0 (https://sitti.vdu.lt/newgenltu-openrail-d-license/).
Copyright: Lithuanian State Digital Solutions Agency (VSSA). Built by Vilnius University and
UAB „Intelektika", funded by NextGenerationEU („Naujos kartos Lietuva").

- **Use:** training is allowed, commercial use included (corpus documentation v1.3, §2.2), but only for
  model training, language technology or building training datasets (licence §5.v).
- **Voice consent (Attachment A 4b):** synthesizing a natural person's voice needs that person's
  prior informed consent. The documentation says the speakers consented to their voices' biometric
  data being used "for project purposes" and signed over their rights in the recordings (§2.1, §2.2,
  §4.2). The project's purpose is a corpus for generating neural voices that third parties can build
  products on. CLARIN-LT's contact for the corpus confirmed in December 2026 that every speaker signed an
  individual consent agreement, that no further agreement is needed, and that trained models may be
  published freely, commercial use included.
- **Sharing a voice:** a trained model probably counts as a Derivative. The SAU voice is shared this way at
  https://huggingface.co/daliusd/lt_LT-sau-medium. Ship the licence text with it,
  make the Attachment A restrictions a condition of your own licence, mark changed files, keep the
  attribution, and don't suggest VSSA, VU or Intelektika endorse it (§5, §7). The model must not
  output personal information from the corpus (Attachment A 10b).
- **Output:** public synthetic audio must be labelled as machine-generated, and a system that talks
  to people must say it isn't human (Attachment A 4c, 4e).
- **Speakers:** keep them anonymous; their contracts rule out identifying or profiling them.
  Two speakers are children (under 15): DEI and ELV. SAU is an adult (35–45).

## The steps

```bash
# 0. On the GPU machine, from the repo root
bash training/setup_cloud.sh

# 1. Data (CPU work: download ~2 GB, write wavs + metadata.csv)
python training/prepare_liepa.py --speakers Edvardas --out data/edvardas
#    all four voices as one multi-speaker model:
python training/prepare_liepa.py --speakers Aiste Edvardas Regina Vladas --out data/all

# 2. A base checkpoint to warm-start from
bash training/download_base.sh pl-m        # or: ru, en, pl-f

# 3. Train (2,000 epochs is Piper's recipe for fine-tunes on under 5 h)
bash training/train.sh lt_edvardas data/edvardas checkpoints/pl/pl_PL/darkman/medium/*.ckpt 2000 32

# 4. Export to ONNX + config that Piper >= 1.9 reads with its Lithuanian phonemizer
bash training/export.sh lt_edvardas runs/lt_edvardas/lightning_logs/version_0/checkpoints/<best>.ckpt

# 5. Listen, on any CPU
python synthesis/piper_accented.py voices/lt_edvardas.onnx texts/mazasis-princas.accented.txt test.wav
```

Monitor with TensorBoard: `tensorboard --logdir runs/`. Listen to checkpoints along the way;
`val_mel` alone doesn't tell you whether stress and intonation sound right.

## Training on an Apple Silicon Mac

`bash training/setup_mac.sh` once, then the same `train.sh`: on macOS it uses the Apple GPU
(`mps`), 8 data-loader workers and bf16 mixed precision. On an M5 Pro, SAU (12.5 h) takes about
14 min per epoch, so 850 epochs is about 8 days of running time. That time can be split up.

```bash
# start, and also continue after a stop: the same command (it resumes from runs/lt_sau/.../last.ckpt)
bash training/train_sau.sh
# stop: Ctrl-C in that terminal; it shuts down cleanly within about a minute
```

- Run it in a terminal tab you keep open (or tmux). A process started in the background with
  `nohup ... &` ignores Ctrl-C and SIGINT; stopping that one needs `pkill -9 -f piper_tts.train`,
  which also works, losing only the epoch in progress.
- On a Mac, `train.sh` runs itself under `caffeinate -i`, which keeps the Mac from sleeping
  while training runs. Locking the screen and the
  display turning off are fine. Closing a laptop's lid sleeps it (unless an external display is
  connected), and logging out ends the run. Keep it on power.
- Keep EPOCHS and BATCH the same on every restart: the learning rate anneals over EPOCHS.

## Experiments worth running

1. **Base checkpoint.** Reginutė was warm-started from the Russian `ru_RU-irina-medium`, and
   listeners hear a Russian colouring in it. Ingutė, fine-tuned further from Reginutė, sounds better.
   Train the same speaker from `ru`, `pl-*` and `en` and compare by ear.
2. **One speaker vs. all four.** A multi-speaker model trained on all 13 h may sound more natural
   for every voice than four separate 3 h fine-tunes.
3. **Corpus stress vs. dictionary stress.** `prepare_liepa.py --plain` ignores the corpus marks.
   Compare how well each voice obeys stress marks in the input.
4. **Beyond Piper "medium".** Piper is small and fast but sounds slightly mechanical. A larger
   model (e.g. Piper "high", StyleTTS2-family models) may sound more natural. Check the licence of
   the base weights first: many strong open TTS models are non-commercial.

## Rough cost

Unknown until the first run. Measure the time per epoch in the first hour and multiply by the planned
epochs. Piper fine-tunes typically take from several hours to a day or two on one modern GPU.
Please add real numbers to this file after a run (GPU type, batch size, epoch time, total cost).

## Speakers are real people

The corpus names its speakers, and some are well-known actors. The CC BY 4.0 licence covers the
recordings, but a voice that is recognizably a specific person can raise personality-rights questions,
especially in advertising. Credit the corpus, label output as AI-generated (EU AI Act, Art. 50), and
take care with voices of public figures.

## Files

| File | Purpose |
|---|---|
| `setup_cloud.sh` | apt packages, piper1-gpl training install, CUDA check |
| `setup_mac.sh` | the same for an Apple Silicon Mac (PyTorch 2.9, Apple GPU check) |
| `prepare_liepa.py` | corpus → `wavs/` + `metadata.csv` (IPA with Lithuanian accents) |
| `prepare_sing.py` | reviewed SING text + wavs → `wavs/` (silence trimmed) + `metadata.csv` + `holdout.csv` |
| `sing_review.py` and friends | stress review of SING transcripts (see the docstrings) |
| `sing_length_check.py` | finds SING phoneme labels (a/e length) that don't fit the word's stress |
| `lt_phoneme_id_map.json` | Piper's default IPA map + `ˋ` = 166 (same as Reginutė/Ingutė) |
| `download_base.sh` | base checkpoints from `rhasspy/piper-checkpoints` |
| `train.sh` | fine-tune command (single or multi-speaker); resumes from `last.ckpt` |
| `train_sau.sh` | `train.sh` with SAU's settings fixed: start and resume |
| `export.sh` | ONNX export + Lithuanian config |
