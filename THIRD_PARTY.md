# Third-party material and licences

The code in this repository is MIT (see `LICENSE`). Everything below belongs to its authors.

## Audio samples (`samples/`)
**All audio here is synthetic (AI-generated), not recorded by a person.**

| Samples | Made with | Licence / terms |
|---|---|---|
| `*piper-reginute*` | [Reginutė](https://huggingface.co/RobertasTa/lt_LT-reginute1-medium), trained on the LIEPA corpus | CC BY 4.0. Credit: Reginutė (lt_LT-reginute1-medium) by Robertas & Claude; LIEPA corpus, Vilnius University |
| `*piper-ingute*`, `*sherpa-ingute*` | [Ingutė](https://huggingface.co/RobertasTa/lt_LT-ingute-medium) | NewGenLTU OpenRAIL-D 1.0 (commercial use allowed; use restrictions apply). Credit: Ingutė (lt_LT-ingute-medium), Robertas & Claude, grown from Reginutė |
| `*liepa*` | LIEPA synthesizer, Vilnius University (2013–2015) | engine BSD-2; voices published free of charge by the LIEPA project |
| `*edge*` | Microsoft Azure neural voices Ona / Leonas via edge-tts | Microsoft's terms; shown here for research comparison only |
| `*speecht5*` | [Arch10/speecht5_tts_voxpopuli_lt](https://huggingface.co/Arch10/speecht5_tts_voxpopuli_lt) | MIT |

## Texts (`texts/`)
- `mazasis-princas*`: a short quotation from the Lithuanian translation of Antoine de Saint-Exupéry's
  *Le Petit Prince* („Mažasis princas“), used as a citation for research and review. The rights to the translation
  belong to its owners.
- `namo-*`: our own test sentences.

## Tools and data used
- kirtis, MIT: https://github.com/Algiras/kirtis
- English Wiktionary, CC BY-SA 4.0, via kaikki.org's extract (https://kaikki.org/dictionary/Lithuanian/):
  `lexicon/homographs.tsv` is derived from its inflection tables and is CC BY-SA 4.0.
- Piper / piper1-gpl, GPL-3.0: https://github.com/OHF-Voice/piper1-gpl (training code is downloaded, not included)
- LIEPA TTS corpus, CC BY 4.0: https://huggingface.co/datasets/meldynamics/liepa-tts
- [SING speech corpus](https://hdl.handle.net/20.500.11821/98) (Pagrindinis garsynas, distributed via CLARIN-LT), NewGenLTU OpenRAIL-D v1.0:
  https://sitti.vdu.lt/newgenltu-openrail-d-license/. © Lithuanian State Digital Solutions Agency;
  built by Vilnius University and UAB „Intelektika", funded by NextGenerationEU („Naujos kartos
  Lietuva"). Commercial use allowed; use restrictions apply (see `training/README.md`). The
  voice trained on its speaker SAU is published under the same licence at
  https://huggingface.co/daliusd/lt_LT-sau-medium, not in this repository.
- Piper base checkpoint pl_PL darkman medium, used as the starting point for fine-tuning: model
  MIT (repository label, https://huggingface.co/rhasspy/piper-voices); trained on the darkman
  dataset, CC0, from https://github.com/OHF-Voice/voice-datasets (the authors ask to cite it).
- svogunas/g2p-lt-lexicon, CC BY 4.0
- laba-diena-tts (LIEPA engine port), BSD-2: https://github.com/aleksas/laba-diena-tts
