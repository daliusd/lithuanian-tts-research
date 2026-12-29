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
   | Two words with the same part of speech and form (*klausė*, *kelių*, *metro*) | an entry or a cue in `src/kirtis/data/lexical_homographs.json` (cues are described in `src/kirtis/lexical.py`), with cases in `tests/test_lexical_context.py` |
   | `lookup` itself stores the wrong form, or the wrong default for homonyms with the same form (*sū̃rio* over *sū́rio*) | an entry with the whole paradigm and its sources in `src/kirtis/data/overrides.json`, if the word has one reading. CONTRIBUTING.md has the rules |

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

## Homographs

A homograph is one spelling with different stress for different readings: *kalbà* "language" /
*kal̃ba* "speaks", *galvõs* gen. sg. / *gálvos* nom. pl., *kelių̃* "roads" / *kẽlių* "knees". None
of them can go into `lt-stress-fixes.json`, which has no context and overrides kirtis's own choice:
*kelyje* was there until 2026-12-27 and forced "road" in *skauda kairiajame kelyje* "knee".

- `find_homographs.py` reads kaikki.org's extract of the English Wiktionary
  ([Lithuanian JSONL](https://kaikki.org/dictionary/Lithuanian/kaikki.org-dictionary-Lithuanian.jsonl)),
  takes every stressed cell of every inflection table, and lists the spellings where two stress
  forms each have a reading the other lacks. Output: `homographs.tsv` (CC BY-SA, from Wiktionary).
  Columns: corpus count (for ranking only), type (`paradigm` one lemma, `pos` different parts of
  speech, `lexical` same part of speech), `tone_only`, `vocative_only`, the forms with their cells,
  and what kirtis's lexicon knows (`kirtis_knows`), lacks (`kirtis_missing`) and hand-curates
  (`kirtis_curated`).
- `homograph_pairs.json` has minimal pairs in kirtis's benchmark format. The sentences are ours,
  and every expected form is a Wiktionary cell (the tester checks this). Run
  `.venv-kirtis/bin/python lexicon/test_homograph_pairs.py`.

- `find_liepa_homographs.py` finds candidates that have no Wiktionary table, with Liepa's stress
  engine. Output: `homographs-liepa.tsv` (594 rows). Most are free variants or Liepa's own inflection
  mistakes, so check each word before using it.
- `homographs-extra.tsv` has the words from there that were checked in LKŽ (headword and accent class)
  and VDU Kirčiuoklis (the exact forms): *plaukite* "wash" / "swim", *kartų* "times" / "generations",
  *sodą* "garden" / "baking soda" and others. The pair tester accepts these forms too.

The table is a list of candidates, not evidence. Wiktionary tables have errors (e.g. *giŕdi*,
*petraũskas*), its extract still has the old acute in 3rd person futures (*naudós* for *naudõs*,
corrected by `fix_future` in `find_homographs.py`) and *morka* in class 4 instead of 2 (corrected by
`FIXED_FORMS`), and verb cells whose tags kaikki could not parse are marked only by the form
(`cell=`), so confirm a form in LKŽ, or by its position in the Wiktionary table, before acting
on it.

Update (2026-12-27, kirtis f40c3fc): kirtis now has reviewed overrides, and a default reading plus
context cues for 20 same-grammar homographs. It gets 65/68 on the pairs; *mès*, *jó* and *sẽniai*
still fail. With the 17 pairs added the same day from the Liepa search, it is 84/102. When only the default decided, the token is `ambiguous`, and `accent.py` lists it for
review. On Wikipedia snippets some cues misfired (*abiem keliais*, *iki kelių mln.*) and the
*klausė* cues missed most lectures (*klausė fizikos ir chemijos paskaitų*); kirtis#21 proposes fixes.

The same search showed that kirtis writes the everyday verbs of *miñti* "remember" with the stress of
*mìnti* "tread" (*prisimìnti, atsimìnti, primìnti*), and *gintì, giñtis* for *gìnti, gìntis* "defend".
Its lexicon has *prisimiñti* (80 of 80); the models override it. The right forms are in
`lt-stress-fixes.json`: LKŽ 2 *miñti* and 2 *gìnti*, every form also in VDU, and *prisimiñti* confirmed
by the repository owner. Two of these verbs have a rare second meaning that the fix now gets wrong:
*primìnti* "press down with the foot" and *giñti* "drive cattle" (*giñti karves*). Mark those by hand.
*minti*, *įminti* and *paminti* are left out, because both meanings are common.

3rd person futures of verbs in *ìr, ìn, ùl* ... also take a circumflex: *virti* has *vir̃s*, like
*virsti*, so *virs* is not a homograph (VDU). `fix_future` now does this.

Update (2026-12-29, kirtis c9fa9d5): kirtis#22 and #23 are merged, so kirtis now has *prisimiñti,
primiñti, gìnti* and *pãtį, pãčią, pãčiai* itself, and `lt-stress-fixes.json` went from 388 entries to
41. The *-mintų* and *-gintų* forms stay here: they are also participles, so they were left out
upstream. A few others (*ginkime, ginkis, gintum, gintume*) stay because kirtis skips its override when
the tagger reports another part of speech. The pairs are at 85/102. *varnas* is proposed in kirtis#25.

Findings (2026-12-22, kirtis 31bb35a; table counts updated 2026-12-25):

- 4,143 spellings, 2,578 of them not vocative-only. In 364 of those kirtis's lexicon lacks
  one of the forms, so it can never output that reading. 68 of these have corpus count ≥ 20,
  e.g. the whole *kelis* "knee" paradigm (*kẽlių, kẽliais, kẽlyje, kẽliai, kẽliuose*),
  *mès* (fut. of *mesti*), *jó* "yes", *tỹla* (pres. of *tilti*), *sáugos* (fut.) and *náudos* (nom. pl.),
  *pẽčiais*.
- On the minimal pairs kirtis gets 55/62. Paradigm homographs whose forms it knows (person,
  case, nom./instr., gen./nom. pl., pronoun/verb) are nearly always right. The failures are the
  missing forms above, plus *vienõs* in *iš vienos pusės*, *sẽniai* "old men" and *val̃džios* nom. pl.
- Two of kirtis's own `HOMOGRAPH_PARADIGMS` forms were wrong: *gal̃vos* nom. pl. should be *gálvos*
  (LKŽ *galvà* (3), "Gálvai šalta"; Wiktionary nom. pl. *gálvos*), and *vaĩšių* should be *váišių*
  (LKŽ *váišės* (1) DŽ; *vaĩšės* (2) is dialectal; Wiktionary *váišių*). Fixed upstream in
  kirtis#6 (bdf33bd), so *vaišių* was taken out of `lt-stress-fixes.json`.
- Wiktionary misses some: *sū́ris* / *sū̃ris* is not found because only one of them has a table.
