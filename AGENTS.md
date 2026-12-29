# Agent rules for this repository

## Stress-marking Lithuanian text

Stress marks decide how the voices speak, so a wrong mark is a wrong voice. Never mark stress from
memory: memory of accents and accent classes is often wrong (*žmõgų*, *rìmtas*, *Miẽlas* were all
"remembered" wrongly).

1. **Run the tools.** `.venv-kirtis/bin/python synthesis/accent.py X.txt --review X.review.md --out /dev/null`
   runs kirtis and Liepa (add `--vdu` for VDU Kirčiuoklis). It lists only the words where the tools
   disagree, or where kirtis is unsure and has more than one form. Each word comes with its
   candidates, the LKŽ entries and the Wiktionary inflection tables of its possible lemmas. Every
   other word keeps kirtis's form. Don't second-guess those.
2. **Decide each listed word from sources.**
   - From the sentence, work out the lemma (with numbered homonyms, which meaning: 1 sū́ris "cheese",
     2 sū̃ris "saltiness") and the form (case, number, gender, tense, person).
   - Find that exact form in a source. A Wiktionary table cell showing the inflected form is best.
     An LKŽ/DŽ headword with its accent class settles the headword itself, and other forms only
     where no table shows them.
   - If the review file does not settle it, look further: Wiktionary pages of other forms or
     languages, lt.wiktionary.org, zodis.eu (LKŽ text), VDU, grammars. Corpora with automatic
     stress (including kirtis's own lexicon counts) are not sources. A Wikipedia place stress
     counts only if the sentence means that place.
   - Pick only among the candidates. If the sources accept more than one candidate for the reading,
     keep kirtis's form.
   - If nothing settles it, write `"form": null`. The word keeps kirtis's form and is marked for
     listening. Don't guess. Ask the user, who is a native speaker: their answer settles it (source
     `native speaker (repository owner)`, quote the form).
3. **Write the decisions** to `X.decisions.json`. For each word give `id`, `word`, `form`, `source`
   (`lkz`, `wiktionary`, or a URL), the `quote` that shows the form exactly as the source has it
   (use `...` to skip text), and a one-line `reason`.
4. **Apply them.** `synthesis/accent.py X.txt --decisions X.decisions.json --out X.accented.txt --report X.report.tsv`
   applies a decision only if its form is a candidate and its quote shows that form. For LKŽ and
   Wiktionary quotes, the quote must also be in the fetched text. Fix any decision it reports as
   not applied.
5. **Report back** the words you changed from kirtis's form, with their sources, and the words left
   for listening.

A confirmed kirtis error also goes into `lexicon/lt-stress-fixes.json`, and upstream as a PR
following `lexicon/README.md`.

## Generating speech

The main voice is SAU, https://huggingface.co/daliusd/lt_LT-sau-medium. `voices/` is not in git: if
`voices/lt_LT-sau-medium.onnx` is missing, run `bash synthesis/download_sau.sh`. Mark the stress first (above),
then run `synthesis/piper_accented.py voices/lt_LT-sau-medium.onnx X.accented.txt out.wav --tune-circumflex`.
The script's default pace and noise were chosen for this voice; keep them. Setup: `synthesis/README.md`.
To train the voice further, `download_sau.sh --checkpoint` also fetches the final checkpoint (846 MB).

## Backing up `data/`

`data/` is not in git. The SAU stress review is backed up in the private repository `daliusd/lithuanian-tts-data`, cloned to
`../lithuanian-tts-data`. After changing `data/sing/sau/words.tsv`, `contexts.tsv` or `data/sau/metadata.csv`, run
`bash ../lithuanian-tts-data/sync.sh save` and offer to commit and push there. If `data/sing/sau` is missing, use
`sync.sh restore`. Never copy those files into this public repository.
