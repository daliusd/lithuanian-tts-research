# Stress fixes

`lt-stress-fixes.json` maps a plain word form (lower case) to its stressed form. kirtis reads it
with `--user-lexicon`, and `synthesis/accent.py` reads it by default. A word found here is never
re-decided by any engine or by the LLM. List every inflected form you need, because a fix for
*klierikas* does nothing for *klierikų*.

## What counts as evidence

A fix needs one of these:

- **Listening.** A recording of a native speaker says it that way, and the sentence means what
  you think it means.
- **LKŽ or DŽ.** `training/lkz_lookup.py` gives the headword and accent class. With numbered
  homonyms (1 sū́ris "cheese", 2 sū̃ris "saltiness"), pick the entry that matches the sentence,
  not the first one.
- **kirtis's own lexicon.** `kirtis lookup WORD` shows a correct `default_form` that the output
  ignores.

An LLM's choice, a Wikipedia article or memory is a reason to check, not evidence. When sources
disagree (the corpus, VDU and the SAU speaker say *žmógų*, while LKŽ gives *žmogùs* class 4),
leave the word alone until someone has listened.

## Sending fixes upstream to kirtis

kirtis is [Algiras/kirtis](https://github.com/Algiras/kirtis). Contributions go through pull
requests from the fork [daliusd/kirtis](https://github.com/daliusd/kirtis). Issue
[#4](https://github.com/Algiras/kirtis/issues/4) lists the cases reported before.

1. **Fix it here first.** Add the forms to `lt-stress-fixes.json`, commit, and note the evidence
   in the commit message. Our output must not wait for upstream.
2. **Classify the error.** `kirtis accent --json` shows the token's `source` and `variants`;
   `kirtis lookup WORD` shows what the lexicon stores.

   | What you see | Where the upstream fix goes |
   |---|---|
   | Homograph resolved the wrong way, and the readings differ in part of speech or form (*kalbõs* / *kal̃bos*) | an entry in `HOMOGRAPH_PARADIGMS` (`src/kirtis/morphology.py`), plus a minimal pair in `benchmarks/data/curated_adversarial.json` |
   | `lookup` has the right `default_form`, `is_homograph` is false, and the output picks another form (*klierìkas*, *Rudẽnį*) | a regression test in `tests/test_engine.py`; the fix is in how the engine weighs the lexicon against the neural models (`src/kirtis/engine.py`) |
   | `lookup` itself stores the wrong form, or the wrong default for homonyms with the same form (*sū̃rio* over *sū́rio*) | a regression test. kirtis has no curated override list yet (its lexicon is compiled from an automatic corpus), so the first PR of this kind has to propose one. Agree on the design with Algiras before writing it |

3. **Make the branch** in `~/projects/kirtis`:

   ```bash
   cd ~/projects/kirtis
   git fetch origin && git switch -c fix/<short-name> origin/main
   # edit, then run the checks from CONTRIBUTING.md:
   ruff check src tests benchmarks examples && mypy src && pytest
   git push -u fork fix/<short-name>          # remote "fork" = github.com/daliusd/kirtis
   gh pr create -R Algiras/kirtis --head daliusd:fix/<short-name>
   ```

   Keep one kind of error per PR. Each word needs a test that fails before the change.
   Follow CONTRIBUTING.md: never add corpus rows ≥ 100,000 to the lexicon, and quote measured
   numbers rather than claims.
4. **Say what the evidence is in the PR**, case by case: the sentence, kirtis's output with
   `source` and `confidence`, the expected form, and the source (LKŽ entry and class, or "heard in
   recording X"). Link issue #4 when the case is listed there.
5. **When it is merged**, update `~/projects/kirtis`, reinstall into `.venv-kirtis`, and remove
   from `lt-stress-fixes.json` only the entries that kirtis now gets right on its own (check with
   `kirtis accent` without `--user-lexicon`).

## Finding candidates

`synthesis/accent.py --review review.md` lists every word where the engines disagree, or where
kirtis is unsure between readings, with the LKŽ and Wiktionary evidence. Words decided against
kirtis's form (see AGENTS.md) are candidates for this file and for upstream. `--eval` also lists the
words where kirtis differs from text that was checked by ear.
