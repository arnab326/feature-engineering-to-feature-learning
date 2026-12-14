# PROMPTS.md — phase 2, parallel

Sessions S1–S5 are done (E1–E9 plus the approved error analysis; see `CLAUDE.md` section 11).
Phase 2 is **six stages**, one of which runs three Claude Code sessions at the same time.

---

## 0. Two things about cost, before anything else

**Parallel terminals do not save tokens. They save days.** Three sessions draw on the same usage
pool, so running them together empties a five-hour window about three times faster. What you buy is
calendar time: three days of work finishing in one. Decide which of those you are short of.

If **windows** are your constraint, run track A on Opus and tracks B and C on Sonnet, or run them
one after another. If **days** are your constraint, run all three at once and accept the window
cost.

The savings that are real, in order:

1. **`/clear` at the end of every session.** Context is re-sent every turn.
2. **One traceback, one diagnosis.** `Diagnose before changing anything. Cause first, then the
   smallest fix.`
3. **`Show the diff only.`**
4. **Name the files.** Phase 2 sessions own a file list (`CLAUDE.md` §12) — put it in the prompt so
   nothing reads the whole repo.
5. **Write the prose yourself.** Website copy and report paragraphs are in the plan doc.
6. **`pytest -q`**, never `-v`.

---

## 1. The six stages

| Stage | What | Parallel? | Model | Windows |
|---|---|---|---|---|
| **1. Foundation** | F0: dataset registry, `--dataset`, `load_transformer`, shared-path env vars, `--sample`/`--device` on the explainers; plus finish `src/export_demo.py` | **no — serial, alone** | Sonnet | 1 |
| **2. Three lenses** | A: F1+F2 · B: F3+F4 · C: F5 | **yes — 3 terminals** | A **Opus**, B Sonnet, C **Opus** | 3–5 |
| **3. Concepts** | F6, F7, F8, F9 | no | **Opus** | 2–3 |
| **4. Audit + export** | F10 *(optional)*, then regenerate `demo.json` with everything | no | Sonnet | 1 |
| **5. Site + animation** | 5a design system and sections 1–7, then **5b sections 8–14 ‖ 5c animation** | 5b and 5c in parallel | Sonnet | 3–4 |
| **6. Close out** | README, report support, repository audit | no | Haiku for prose, **Opus** for the audit | 1–2 |

**Total 11–16 windows, but only six things happen in sequence.** At two windows a day that is
roughly a week of calendar time rather than two.

**Why Opus on A and C.** Chi-square on the wrong matrix, an overlap without its chance baseline, a
probe without a control task, an SAE trained against gold labels instead of predictions: all
produce confident, plausible, wrong numbers that survive into the report. Track B is mostly
plumbing a second dataset through code that already works, and it fails loudly. Switch with
`/model` mid-session.

---

## 2. Setting up the parallel tracks

Once, after stage 1 is merged to `master`:

```bash
# from the main repo
git worktree add ../fl-A -b feat/chi2-rq4
git worktree add ../fl-B -b feat/ag-news
git worktree add ../fl-C -b feat/probing
```

Open each folder in its own VS Code window and run `claude` in each. All three share one virtual
environment and one copy of the data and models — never re-download into a worktree:

```powershell
# PowerShell, in each terminal, before `claude`
..\feature-engineering-to-feature-learning\.venv\Scripts\activate
$env:FL_DATA_DIR   = "C:\path\to\feature-engineering-to-feature-learning\data"
$env:FL_MODELS_DIR = "C:\path\to\feature-engineering-to-feature-learning\models"
```

```bash
# bash equivalent
source ../feature-engineering-to-feature-learning/.venv/bin/activate
export FL_DATA_DIR=$PWD/../feature-engineering-to-feature-learning/data
export FL_MODELS_DIR=$PWD/../feature-engineering-to-feature-learning/models
```

**The one rule that makes this work:** each session edits only the files its track owns
(`CLAUDE.md` §12). `src/config.py`, `src/data.py` and `requirements.txt` are shared and frozen for
the duration of stage 2. A track that needs a new config value stops and asks you.

Merge each branch into `master` as it goes green, one at a time, running `pytest -q` after each.
Stage 3 cannot start until track B is merged.

**Clean up afterwards:** `git worktree remove ../fl-A` and so on.

---

## 3. Every session

Open with — and add the track's file list, which is what stops it reading the whole repo:

```
Read CLAUDE.md including section 11 and section 12. I am on track <A/B/C>; you may edit only the
files that track owns. In three lines: what is done, what is next, what is blocked. No code yet.
```

Close with, then `/clear`:

```
Update CLAUDE.md section 11 only — the experiment table in section 5 and the Done/Next bullets —
in the style already there: what was built, which commit, the decisions taken, and any anomaly
worth remembering. Then one paragraph for my project logbook.
```

That status style is the most valuable thing in your repository. Keep writing it the way it is
written now.

---

## 4. The stages

### Stage 1 — Foundation (serial, alone, nothing else running)

```
Read CLAUDE.md, especially sections 5 and 11. This session changes shared files only, and no other
session is running. Five small changes, in this order, each committed separately.

1. src/config.py: a DATASETS registry keyed by name, holding for each dataset its label map, its
   paths, and its model directory. "sentiment" keeps every current path and label map byte for
   byte — nothing about phase 1 may change. Add "ag_news" with the four-class label map. Add
   load_transformer(dataset) returning the saved model and tokeniser for that dataset. Add
   FL_DATA_DIR and FL_MODELS_DIR environment-variable overrides for the data and model roots,
   defaulting to the current paths, so parallel git worktrees can share one copy.

2. src/data.py: a --dataset flag. For ag_news, load from the datasets library and take a fixed
   subset of 10k train and 2k test sampled with SEED, recording the counts in
   results/dataset_summary.json under its own key. The sentiment path is untouched and its existing
   assertions still run.

3. src/explain_linear.py, src/explain_transformer.py, src/occlusion.py: add --sample N (score N
   test/original documents drawn with random.Random(SEED), writing to
   results/explanations/sample<N>_*.json) and --device. Without these flags every output must stay
   byte-identical to the current files — prove it by rerunning the dev check and diffing.

4. src/export_demo.py: as planned before, reading only from results/ and writing
   web/public/data/demo.json. It needs the invented-word example, so first write a tiny script that
   predicts and explains that one sentence into results/ — never type its numbers.

5. Run pytest -q and the dev checks; confirm byte-identical outputs for everything that existed
   before.

Plan first. These are shared files and three sessions will branch from this commit, so correctness
here matters more than speed.
```

**Gate:** every phase-1 output reproduces byte for byte. If anything changed, stop — the parallel
tracks would inherit the drift.
**Commit:** one per numbered item.

---

### Stage 2, track A — chi-square and RQ4 (Opus)

The most important session in phase 2: it is what makes the project answer its own title.

```
Read CLAUDE.md sections 2, 5, 11 and 12. I am on track A and own src/select.py,
src/rq4_overlap.py, tests/test_select.py and tests/test_rq4.py. Edit nothing else.

src/select.py (F1):
- Chi-square on BINARY TERM PRESENCE via CountVectorizer(binary=True), not on TF-IDF values.
  sklearn's chi2 accepts a TF-IDF matrix and returns numbers, but they are not the statistic in my
  methodology chapter. If you think otherwise, say so and let me decide.
- Fit on the TRAINING split only, through src.data.load_split. Add an assertion that fails loudly
  if it is handed more rows than the training split holds.
- Top 50 terms per class: term, class, chi-square value, rank. Works for 2 or 4 classes.
- Writes results/chi2_selected_<dataset>.json including the vocabulary size, plus a top-20 bar
  figure and a run log.

src/rq4_overlap.py (F2):
- Reads the chi-square file and an explanation file, using the existing word_spans convention and
  the {"tokens","scores","predicted","proba","meta"} schema. `null` and `unassigned` words are
  excluded everywhere, as in E7.
- Shared vocabulary: chi-square terms that receive a non-null attribution in at least 3 documents.
  Record its size.
- Spearman rho between chi-square score and mean ABSOLUTE attribution per word. Compute Spearman
  the way src/stability.py already does it, so the project has one implementation.
- Top-k overlap at k = 10, 20, 50, each with the chance baseline k / |shared vocabulary|.
- Internal validity check: rho between chi-square and E2's own coefficients. Both are lexical
  statistics over the same corpus and should agree strongly. If they do not, say so loudly rather
  than reporting it as a finding.
- Writes results/rq4_overlap_<dataset>.json, a rank-versus-rank scatter figure, and a run log.

Develop against the existing 40-entry E6 explanation files. When track B's 200-document sample
lands in results/explanations/, rerun F2 against it — 20 documents is too thin for a per-word
average and the headline rho must come from the wider set.

Tests: chi-square on a tiny hand-made corpus whose contingency counts I can check by eye; the
chance baseline for a toy vocabulary.

Plan first.
```

**Gate:** the chi-square-versus-coefficient correlation is high. Near zero means something is
broken — find it before going further.

---

### Stage 2, track B — AG News (Sonnet, plus one Colab trip)

```
Read CLAUDE.md sections 5, 11 and 12. I am on track B and own src/train_transformer.py,
src/evaluate.py, the Colab notebook and their tests. Do not touch src/config.py, src/select.py or
src/probe.py — if you need something in config, stop and tell me.

1. --dataset on src/train_transformer.py and src/evaluate.py, defaulting to sentiment so every
   existing command keeps working unchanged. Model directories come from config's DATASETS entry.
   Same backbone, same hyperparameters, max_length decided the same way from dataset_summary.json.
2. Multi-class support in src/evaluate.py: per-class metrics and an NxN confusion matrix for four
   classes. The sentiment outputs must stay byte-identical — rerun --all and diff.
3. Update the Colab notebook to take --dataset and to run, in one trip: the ag_news fine-tune, then
   `python -m src.explain_transformer --sample 200 --device cuda` on the SENTIMENT model, then
   `python -m src.explain_linear --sample 200` and `python -m src.occlusion --sample 200`. Zip
   results/ only; the model comes home separately.

Smoke-test everything locally with a tiny --limit before I take it to Colab. Plan first.
```

Then the Colab trip, then back locally:

```
Run src.evaluate --all for ag_news and report the table. Do not interpret it and do not write the
numbers anywhere else.
```

**Gate:** four-class accuracy is sensible; sentiment outputs unchanged; the 200-document sample
files exist, so track A can finish F2.

---

### Stage 2, track C — probing (Opus)

```
Read CLAUDE.md sections 5, 11, 12 and rule 14. I am on track C and own src/probe.py and
tests/test_probe.py. Edit nothing else.

DistilBERT has SIX transformer layers, so there are SEVEN hidden states including the embedding
output. Code, outputs and figures all say seven.

- Cache mean-pooled hidden states per layer for two variants: the PRETRAINED
  distilbert-base-uncased and my fine-tuned sentiment model, loaded via config.load_transformer.
  Cache to disk under the models root so probes rerun in seconds. Respect --device.
- Three properties: sentence length in tokens (thirds); dependency-parse tree depth from spaCy
  (thirds); and the sentiment label.
- One logistic-regression probe per layer per property per variant. No hidden layer.
- 70/30 split over documents, stratified, probe fitted on the probe-train portion only, SEED.
- TWO baselines per probe, both required: majority-class accuracy, and a CONTROL TASK — the same
  probe fitted to randomly assigned labels from the same distribution. Report
  selectivity = accuracy minus control accuracy.
- Writes results/probing.csv (variant, layer, property, accuracy, majority, control_accuracy,
  selectivity), a figure per property, and a run log.

spaCy is a new dependency — tell me which model you need and wait; I will add it to
requirements.txt myself.

Plan first. Report the numbers; do not interpret them.
```

**Gate:** probes beat majority somewhere and selectivity is positive. High accuracy with near-zero
selectivity is a finding, not a failure — it goes in the report.

---

### Stage 3 — Concepts (Opus, serial, after B is merged)

Read the ClassifSAE paper and skim `github.com/orailix/ClassifSAE` **before** this session.

```
Read CLAUDE.md sections 2, 5 and 11. Two modules, in two turns — sae.py first, then concepts.py.

src/sae.py (F6, F7). Trains on CACHED [CLS] vectors from the ag_news model, with no language model
loaded, so it runs locally on my 4 GB GPU.
- Cache [CLS] states for the ag_news train and test subsets, scaled so mean ||h|| = sqrt(d).
- TopK encoder keeping the K largest of M pre-activations; decoder with unit-norm columns.
  Defaults K=10, M=768, both CLI flags, both logged as OUR choices.
- Normalised reconstruction loss.
- Classification loss on the first 20 latents, trained to reproduce the classifier's PREDICTED
  label, never the gold label. Comment why: the concepts must explain the model, not the task.
- Activation-rate sparsity loss as in the paper.
- --model {topk, classifsae}: topk zeroes the classification and sparsity weights and is the
  baseline. --lambda-cls takes a list, for a three-value sensitivity run.
- Report and log the DEAD LATENT COUNT every run.
- Writes results/sae_training_<model>.json. No concept analysis in this file.

If training diverges or more than half the latents die, stop and tell me rather than sweeping
hyperparameters.
```

Then:

```
src/concepts.py (F8, F9), over the 20 class-concept latents of each SAE. Every metric carries its
baseline, in the same row.
- RAcc: head accuracy on the reconstruction from the 20 concepts only. Baseline: full-model accuracy.
- Conditional flip rate: share of documents where a concept is active AND zeroing it changes the
  predicted label. Baseline: zeroing a randomly chosen active latent, SEED.
- ConceptSim: mean pairwise cosine similarity of MiniLM embeddings among activating documents.
  Baseline: random document sets of equal size. Cite the ClassifSAE paper — check whether this
  metric is theirs before we present it as ours.
- Enriched words: top 10 by smoothed log-odds between activating and non-activating documents.
- F9, MY CONTRIBUTION: share of each concept's top-10 enriched words appearing in the chi-square
  top-50 for its dominant class, against the chance baseline 50 / |vocabulary|.
- Writes results/concepts.json: per concept, id, dominant class, enriched words, five activating
  examples, all four metrics and their baselines.

If ConceptSim sits at the random baseline and flip rates are near zero, report exactly that.
```

**You do:** read the twenty concepts and write one honest sentence each on whether the name fits.

---

### Stage 4 — Audit and export

```
Optional first half. src/audit.py on tweet_eval/offensive, same backbone: shortcut test (strip
@user and URLs, re-predict, report the share that changes); artifact flag (@user, http, rt, amp,
co, url in a concept's top-10); single-word flag (top word in >60% of activating tweets, the 60%
recorded as our choice). SAFETY: mask with better-profanity before anything reaches results/, and
export no raw tweets. If nothing is flagged, say so and stop.

Second half, not optional. Extend src/export_demo.py to write web/public/data/ as several files
rather than one: meta, accuracy, rq4, probing, concepts, audit, examples. Fail loudly on a missing
source; if a module did not run, write {"status": "not_measured"} so the site can say so honestly.
Also write docs/DATA_CONTRACT.md describing every field.
```

**You do:** read `audit.json` by hand before it goes near a public page.

---

### Stage 5a — Site foundation (serial)

```
Read CLAUDE.md and section 7 of the Plan v2 tab. Build the FeatureLens site in web/: Next.js App
Router, TypeScript, Tailwind, STATIC EXPORT for Vercel. No backend, no live inference. Charts are
hand-rolled SVG — no charting library.

Design system first:
- Two hues, one for engineered features and one for learned representations, used for nothing else
  anywhere. Tokens, defined once.
- One StatCard used for EVERY number on the site: label, value, baseline or interval, and a small
  link to its source file.
- One Section with a one-sentence summary and a "how this was measured" disclosure revealing the
  formula and the file.
- Sticky section navigation; sample-data banner until real data loads.

Then sections 1–7: hero (title, my name, Dr. Nikita Dalal, course, one finding sentence, two
buttons); animation placeholder; the four research questions as cards; setup table; accuracy chart
with error bars; the counterfactual robustness slope; and the RQ4 panel — rho card, top-k overlap
bars with a LABELLED chance line, both word lists side by side with shared words linked, and the
rank-versus-rank scatter.

Every value from web/public/data/*.json; a missing value renders "not measured", never zero.
`npm run build` must pass. Plan the component tree first.
```

### Stages 5b and 5c — in parallel, two terminals

**5b, sections 8–14** (owns `web/components/sections/`):

```
Read CLAUDE.md. Sections 8–14 using the existing design system and StatCard, editing only
web/components/sections/ and the page that lists them.
8. Inside the layers: accuracy by layer, one line per property, TWO panels (pretrained,
   fine-tuned), majority baseline dashed, a toggle switching the axis to selectivity.
9. Inside the concepts: ClassifSAE vs plain TopK on RAcc, flip rate and ConceptSim, each against
   its baseline; then the concept explorer — 20 cards, filter by class, each with enriched words,
   activating examples, its metrics, and a chi-square-overlap badge.
10. Audit: shortcut bars, verdict list, flagged concept cards, content note. Render the section as
    "not measured" if audit.json says so.
11–14. What explanations do and do not show; limitations; reproduce it; references. I will paste
   the prose for 11 and 12.
```

**5c, the animation** (owns `web/components/animation/`):

```
Read section 8 of the Plan v2 tab — the nine-shot storyboard with timings. Build it as SVG plus CSS
keyframes in web/components/animation/, one component per shot, one elapsed-time value so captions
and visuals cannot drift. Edit nothing outside that folder.

Burned-in captions readable small; complete sense with the sound off; under prefers-reduced-motion
no autoplay, showing shot 7 as a still with a play button and the nine frames as a captioned strip.
Same two hues as the site.

Shots at 0:52, 1:04 and 1:16 use REAL output from web/public/data — real word lists, real concept
names, a real overlap number. If the concepts did not come out nameable, tell me and we change the
captions rather than inventing tidy ones.

Build shots 1–3 and show me before continuing.
```

**You do:** screen-record the animation to MP4 onto the laptop you will present from.

---

### Stage 6 — Close out

```
Read CLAUDE.md. Two tasks.

1. Rewrite README.md so a clean clone reproduces every number: what the project is (reproduction
   plus extension, no novelty claims), both datasets and their licences, setup, the experiment
   commands in order for E1–E9 and F0–F10, what each results/ file holds, the site URL, and a
   reproducibility table of Python version, OS, hardware, library versions and each experiment's
   runtime from the run logs. No metric value in the README — link to the results files.

2. Audit the repository against CLAUDE.md and report findings with file and line. Check: any number
   not traceable to results/; anything fitted from data that touches validation or test, ESPECIALLY
   the chi-square selection; a second seed or label map; tracked files under data/ or models/; any
   secret in the history; phrasing claiming novelty or saying a model "thinks" or "focuses on"; any
   metric reported without its baseline; any text saying DistilBERT has twelve layers; experiments
   beyond F9; tests that assert nothing; hard-coded values in web/.

Fix nothing yet. Report first.
```

Run the audit again the night before submission.

---

## 5. Prompts to never give

| Do not say | Why |
|---|---|
| "Fill in the results table" | Plausible numbers, and everything downstream becomes fiction |
| "Make the concepts more interpretable" | Selecting on the outcome. Report what you got |
| "Try a lower threshold until something is flagged" | Fishing. The null result is the result |
| "Just refactor config.py while you're there" | Shared file. It breaks the other two terminals |
| "Build the website" | Too large. Four mediocre components you cannot explain |
| "Just make the test pass" | The fix becomes the assertion and the bug survives |
| "Add another SAE variant" | Scope creep. It is already in the six-month plan |
| "Explain what the model is thinking" | Wrong framing, and it leaks into the report and the viva |

---

## 6. Rhythm and gates

Open with the status prompt including your track. One stage. Plan, review, implement, test, read the
diff, commit, merge when green. Close with the status prompt, push, `/clear`. Do the offline work —
reading concepts, tagging errors, writing prose, recording the animation — while a window cools.

**The gates are dates, not feelings.**

- **20 December** — if F1, F2 and F5 are not committed, drop the SAE arm. The project stands on
  lenses 1 and 2 and is still dense, complete and ahead of the cohort.
- **29 December** — figure freeze. No new experiments in any state.
- **4 January** — site and animation frozen; text changes only.

**Weekly, one question:** could you defend every line committed this week without saying "Claude
wrote that"?
