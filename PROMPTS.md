# PROMPTS.md — the fast path

Eight sessions, one per usage window. Each session is a single Claude Code conversation that you
`/clear` at the end. Work through them in order.

---

## 0. Where your tokens actually go

Merging 23 prompts into 8 saves some overhead, but it is not the main lever. These are, in order of
how much they save:

1. **`/clear` between sessions.** Context is re-sent with every turn. A conversation that has been
   running for three hours costs several times what a fresh one does for the same work. Clear at the
   end of each session below, without exception. This is the single biggest saving available to you.
2. **Don't debug in a loop.** Paste the traceback **once** with `Diagnose before changing anything.
   Tell me the cause first, then the smallest fix.` Three blind "try again" rounds cost more than
   the feature did.
3. **Ask for diffs, not files.** Add `Show the diff only, not the whole file` to any follow-up. A
   300-line file echoed back three times is 3,000 wasted tokens.
4. **Quiet test output.** `pytest -q`, never `-v`. Ask it to show failures only.
5. **Match the model to the session.** See the Model column in section 1. Scaffolding, components
   and prose do not need your strongest model; the attribution and analysis code does. Effort level
   affects consumption too — lower it for mechanical sessions.
6. **Write prose yourself.** README text, website copy and report paragraphs are cheap for you and
   expensive in a coding session. The project plan already has the copy — paste it, don't generate
   it.
7. **Don't let it search the repo.** Name the files: `In src/data.py and tests/test_data.py, ...`
   An unscoped request makes it read half the project first.
8. **One Colab run per push.** Each round trip costs you ten minutes of window time doing nothing.

`CLAUDE.md` costs roughly 2,500 tokens per session. That is worth paying — it is what stops the
expensive mistakes.

---

## 1. Window plan

| Session | Produces | Model | Windows | Gate before moving on |
|---|---|---|---|---|
| S1 Foundation | repo, config, data loading, assertions, inspection notebook | Haiku for turn 1, Sonnet for turn 2 | 1 | `python -m src.data --check` passes; you have read ten original/revised pairs |
| S2 Classical arm | E1, E2, and `evaluate.py` — the one place metrics are computed | Sonnet | 1 | validation accuracy clearly above 50% |
| S3 Deep arm | E3 in Colab, then E4 and E5 | **Opus** for `train_transformer.py`, Sonnet for the notebook and the runs | 1–2 | both models evaluated on both test sets; the two sets give different numbers |
| S4 Explanations | linear contributions, Integrated Gradients, occlusion fallback | **Opus** | 1–2 | the sum-to-log-odds test passes; highlights look sane |
| S5 Analysis | E7, E8, E9, error analysis, `demo.json` | **Opus** for `overlap.py` and `faithfulness.py`, Sonnet for the rest | 1–2 | overlap reported with its chance baseline |
| S6 Website | scaffold, side-by-side demo, three charts | Sonnet | 2 | works at 375px, keyboard-navigable, no hand-typed numbers |
| S7 Animation + fallback | seven-shot animation, Streamlit demo | Sonnet; Haiku for the Streamlit file | 1–2 | animation readable with sound off; Streamlit deployed |
| S8 Close out | README, reproducibility appendix, audit | Haiku for the README, **Opus** for the audit | 1 | the audit returns nothing serious |

**Total: 10–14 windows.** At two windows a day that is about a week of calendar time, which leaves
slack inside the four-week plan. Watch the real figure in Settings → Usage rather than trusting
this estimate — it depends on your plan, your repo size and how much the model reads each turn.

**The rule behind the model column: use the strongest model where a wrong answer looks right.**
Scaffolding, React components and prose fail loudly — you see the error immediately. A subword
aggregation that is silently off by one, a baseline equal to the input, an overlap metric without
its chance correction: those produce confident, plausible, wrong output that survives into your
report. That is where Opus earns its cost. Switch with `/model` mid-session; you do not need a new
conversation.

**If you run out of windows**, the minimum that is still a complete project is S1, S2, S4, S5, S6
with precomputed data only, and S8. Sessions 3 and 7 are the ones to sacrifice — losing S3 means
stepping down to frozen embeddings plus logistic regression, which still answers your research
question.

---

## 2. Setup, once

```bash
mkdir feature-engineering-to-feature-learning && cd feature-engineering-to-feature-learning
git init && python3.11 -m venv .venv && source .venv/bin/activate
```

Put `CLAUDE.md` and `PROMPTS.md` at the root, open the folder in VS Code, and run `claude` in the
integrated terminal.

**Start every session with this, and nothing else:**

```
Read CLAUDE.md including the Current status section. In three lines: what is done, what is next,
what is blocked. No code yet.
```

**End every session with this, then `/clear`:**

```
Update the Current status section of CLAUDE.md only. Then give me one paragraph for my project
logbook describing what we did.
```

---

## 3. The Colab bridge

Only session 3 needs it.

```python
!git clone https://github.com/<you>/feature-engineering-to-feature-learning.git
%cd feature-engineering-to-feature-learning
!pip install -q -r requirements.txt
!python -m src.data --download
!python -m src.train_transformer
!zip -r artifacts.zip models/ results/
from google.colab import files; files.download('artifacts.zip')
```

Unzip into your local repo. Never edit code in a Colab cell — edit in VS Code, push, re-clone.
`Runtime → Change runtime type → GPU` first, or you will fine-tune on a CPU and lose the window.

---

## 4. The eight sessions

### S1 — Foundation

Two turns. Wait for the schema report before letting it write `src/data.py`.

**Turn 1:**

```
Read CLAUDE.md. Two things in this order, and stop after the second.

1. Create the repository skeleton from section 4: directories, .gitignore matching rule 7,
   requirements.txt pinning scikit-learn pandas numpy matplotlib transformers torch captum
   datasets statsmodels joblib pytest, a README stub with the title and one paragraph, and
   src/config.py holding SEED=13, LABELS={0:"negative",1:"positive"}, all paths via pathlib, and
   set_seeds() covering random, numpy and torch. Nothing else in config.py.

2. Download https://github.com/acmi-lab/counterfactually-augmented-data into data/raw/ and report,
   without writing any code: the file tree, the file format, the EXACT column headers, rows per
   file, class balance per file, and three truncated example rows.

Then stop. Do not write src/data.py yet.
```

**Turn 2** (after you have checked the schema against what the plan assumed):

```
Using those real column names, write src/data.py:
- download_raw(), idempotent
- load_split(split, version) -> (texts, labels, ids); split in train|dev|test,
  version in original|revised
- clean(text): strip HTML break tags, collapse whitespace, nothing else
- assert_pairing(): every revised doc pairs with one original in the SAME split
- assert_no_leakage(): revised-test ids == original-test ids; no id in two splits
- __main__ with --download and --check

Then tests/test_data.py with an inline fixture, no downloads, including a test that
assert_no_leakage FAILS on bad input. Then notebooks/01_data.ipynb importing from src only,
producing: counts per split and class, class balance with a note on whether accuracy is a fair
headline, length median/p90/max plus a histogram, truncation percentage at max_length 256 and 384,
duplicate checks, the assertion output, ten original/revised pairs side by side with differences
marked, and genre-word counts per class. Write the numbers to results/dataset_summary.json.

Run pytest -q and show failures only. Show diffs, not whole files.
```

**You do:** read ten of those pairs yourself and write notes. This is where you learn what your
project is about, and it cannot be delegated.

**Commit:** `feat: repository, config, data loading with leakage assertions, inspection notebook`

---

### S2 — Classical arm and the measurement engine

```
Read CLAUDE.md. Write two modules.

src/train_linear.py (E1, E2): a Pipeline of TfidfVectorizer -> LogisticRegression(max_iter=2000),
run twice with ngram_range (1,1) and (1,2). Tune only C on a small grid, selected on the VALIDATION
split only. Fit on train only. Save each fitted pipeline to models/ and
results/metrics_linear_<variant>.json with config, train and validation scores, vocabulary size and
runtime. Print the config before training. Do not touch any test set in this file.

src/evaluate.py — the ONLY place any metric is ever computed:
- evaluate(model_path, split, version) -> accuracy, macro-F1, per-class precision/recall/F1,
  support, confusion matrix
- a 95% confidence interval for accuracy by normal approximation, with n in the output
- confusion_matrix_figure(): labelled 2x2 PNG into results/figures/
- mcnemar(model_a, model_b, split, version) -> contingency counts and p-value
- --all mode writing one tidy results/metrics.csv: experiment, model, split, version, seed,
  metric, value

Tests: a saved pipeline reloads and reproduces a known prediction; two runs with the same seed give
identical metrics. No expected metric values hard-coded anywhere.

Plan first — files, functions, tests — then wait for my go-ahead.
```

**Gate:** if validation accuracy is near 50%, the label map is inverted. Fix that before anything
else; every explanation downstream depends on it.

**Commit:** `feat: TF-IDF baselines (E1, E2) and the evaluation engine`

---

### S3 — Deep arm

```
Read CLAUDE.md. Write src/train_transformer.py: fine-tune distilbert-base-uncased for binary
sequence classification on the ORIGINAL training split.

- max_length read from results/dataset_summary.json, not guessed
- lr 2e-5, batch 16, 3 epochs, early stopping on validation macro-F1
- device auto-detected; must run on CPU unchanged, just slowly
- save_pretrained to models/distilbert/, plus a run log with every hyperparameter, the device and
  the wall-clock runtime
- seeding through src.config.set_seeds
- keep the training loop as simple as possible; no test-set evaluation in this file

Also notebooks/03_colab_train.ipynb: clone, pip install, download data, run this module, zip
models/ and results/ for download. Nothing else in it.

Plan first.
```

Push, run it in Colab, bring the artefacts back, then:

```
Run E4 and E5 using src/evaluate.py unchanged.

E4: evaluate the E2 pipeline and models/distilbert on BOTH test sets, original and revised. No
retuning, no threshold changes. Write into results/metrics.csv and generate all four
confusion-matrix figures.

E5: retrain E2 and E3 with seeds 13, 21, 42; extend metrics.csv with per-seed rows; write
results/metrics_summary.csv with mean and standard deviation per model, split and metric.

Report the numbers as a table. Do not interpret them and do not write them anywhere else.
```

**Gate:** if the original and revised test sets give identical accuracy to the decimal, the same
file was loaded twice. If the transformer sits at exactly chance, labels are misaligned or the
learning rate is far too high — diagnose, do not retry blindly.

**If no GPU in two days:** step down. `Replace the fine-tuning arm with frozen DistilBERT
embeddings plus logistic regression, keeping the same interfaces, and note the switch in
CLAUDE.md section 10.` Everything downstream works unchanged.

**Commit:** `feat: DistilBERT fine-tuning and evaluation on both test sets (E3, E4, E5)`

---

### S4 — Explanations

```
Read CLAUDE.md. Three modules, all emitting the SAME schema:
{"tokens": [...], "scores": [...], "predicted": int, "proba": float}

src/explain_linear.py (E2 pipeline):
- global_top_features(n=25) -> most positive and negative coefficients, to JSON and a bar figure
- explain_document(text) -> per-feature contribution = tfidf * coefficient, aggregated to WORD
  level, plus the intercept
- a test asserting contributions + intercept == decision_function output within 1e-6. This
  exactness is the point of the linear arm and I will be examined on it.

src/explain_transformer.py: Captum LayerIntegratedGradients on the embedding layer.
- target = the PREDICTED class, recorded in the output
- baseline = all-[PAD], as a parameter so [MASK] can be tried
- n_steps=50 default; return the convergence delta
- AGGREGATE SUBWORD ATTRIBUTIONS TO WORDS by summing within each word using the tokeniser's offset
  mapping. Subword-level output is unusable.

src/occlusion.py: model-agnostic fallback — delete each word, re-predict, record the drop in the
predicted class probability. Same schema, works for both models.

Plan first. If Captum resists for more than an hour, stop and tell me — we switch both models to
occlusion, which is defensible because it makes the comparison more directly comparable.
```

**Gate:** look at the highlights on a review you understand. All-zero attributions mean the forward
function is wrong or the baseline equals the input.

**Commit:** `feat: attributions for both pipelines with occlusion fallback`

---

### S5 — Analysis and export

```
Read CLAUDE.md. Four analyses and one export, all over ONE fixed set of 20 test documents saved to
results/explained_documents.json and used by everything downstream.

src/overlap.py (E7):
- edit_spans(original, revised): word positions the human replaced or deleted, via
  difflib.SequenceMatcher over whitespace tokens
- edit_overlap_at_k = |top-k words ∩ edit spans| / min(k, |spans|), for k = 5 and 10
- chance_baseline(): expected overlap for k randomly drawn words, analytic or 1000 draws at the
  project seed. NOT optional — the metric is meaningless without it
- results/overlap.csv: doc_id, model, k, overlap, chance
- a test on a hand-made pair where I can verify the spans by eye

src/faithfulness.py (E8): comprehensiveness and sufficiency per DeYoung et al. (2020). ONE
remove_words(text, positions) helper used identically for both models — delete the words and re-run
the full pipeline; never zero out features for the linear model. k in {1, 5, 10, 20% of words}.
results/faithfulness.csv plus a figure, one line per model.

Stability (E9): recompute Integrated Gradients at n_steps 50 and 200 on the same documents; report
Spearman correlation and Jaccard@10 per document to results/stability.csv.

Error analysis: cross-tabulate the two models' per-document correctness on the original test set
into four cells; write counts to results/error_cells.csv; export 10 documents from each
disagreement cell to results/error_samples.md with both predictions, both confidences, the text,
and an EMPTY "cause" column for me to fill. Do not tag them and do not suggest tags.

src/export_demo.py: read ONLY from results/, write web/public/data/demo.json with generated_at,
the git commit hash, the metrics summary, the overlap table with chance baselines, the faithfulness
curves, six example documents (text, both predictions and confidences, both word-score arrays, the
human edit spans, the revised version), one example containing an invented word, and the dataset
summary. Fail loudly on any missing source file — never substitute a default.

Plan first. Report numbers; do not interpret them.
```

**You do:** read and tag the 20 error documents by hand. That table is what examiners ask about.

**Commit:** `feat: overlap, faithfulness, stability, error analysis and demo export (E7-E9)`

---

### S6 — Website

```
Read CLAUDE.md and section 9 of the project plan. Scaffold a Next.js app in web/ with TypeScript
and Tailwind, then build the two components that matter. Every value comes from demo.json; a
missing value renders "not measured", never a zero.

Page: one scrolling page with anchored sections — hero, the problem, two ways to build, the
experiment, the demo, the evidence, what explanations show, limits, reproduce it, references —
plus /method and /results sub-pages. Non-demo sections are stubs with headings for now; I will
paste the copy myself.

The demo component: two columns, same input above both, stacking below 768px with each pipeline
separately headed. Stages per column — what the model sees (engineered features left, with
out-of-vocabulary words struck through and labelled "never seen in training, ignored"; subword
pieces right), verdict with confidence, the review with per-word attribution shading, top five
positive and negative words, and the fixed honest caption per side. Required: a result on screen on
first load with no interaction; a badge reading "Precomputed — computed <date>"; buttons for "Try
the counterfactual version" and "Try a word the models have never seen"; attribution carries a +/−
sign as well as colour, never colour alone; aria-live="polite" announcing verdict and confidence in
words; a visually hidden label on each highlighted token; full keyboard traversal with a visible
focus ring.

The evidence section: three charts from demo.json — accuracy by model and test set as grouped bars
with error bars from the seed runs; Edit-Overlap@5 per model with a clearly LABELLED dashed chance
baseline; comprehensiveness against k, one line per model. Each with a one-sentence text
alternative and a link to the source CSV. Then the main results table and the confidence interval
sentence.

Plan the component tree first. No live inference in this session.
```

**Gate:** tab through the page; view it at 375px; cover the colours and check the signs still carry
the meaning. The chance-baseline line must be impossible to miss.

**Commit:** `feat: website with side-by-side demo and evidence charts`

---

### S7 — Animation and fallback

```
Read section 10 of the project plan, which has the seven-shot storyboard with timings. Build it as
SVG plus CSS keyframes in web/components/animation/, one component per shot, driven by a single
elapsed-time value so captions and visuals cannot drift.

Required: burned-in captions readable at small sizes; complete sense with the sound off; under
prefers-reduced-motion no autoplay, showing shot 6 as a still with a play button and the seven
frames as a scrollable captioned strip. Shot 6 uses REAL attributions from demo.json for a document
where the two models genuinely differ — if none exists in the set, tell me and do not invent one.

Build shots 1 to 3 and show me before continuing.

Then app_streamlit.py: one file under 150 lines, both models loaded locally, a text box, two
columns with each model's verdict, confidence and highlighted text. Reuse src/, no
reimplementation. Working beats pretty — this is my defence backup.
```

**You do:** screen-record the animation to MP4 and put that file on the laptop you will present
from. Twenty minutes, and it removes the most likely way for your demo to fail.

**Commit:** `feat: explainer animation and streamlit fallback`

---

### S8 — Close out

```
Read CLAUDE.md. Two tasks.

1. Rewrite README.md so a clean clone reproduces every number: what the project is (reproduction
   plus extension, no novelty claims), dataset and licence, setup commands, experiment commands in
   order, what each results/ file holds, the demo URLs, and a reproducibility table of Python
   version, OS, hardware, library versions and each experiment's wall-clock runtime pulled from the
   run logs. No accuracy figure in the README — link to results/metrics.csv so each number exists
   once.

2. Audit the repository against CLAUDE.md and report findings with file and line. Check: any number
   in code, comments, markdown or web/ not traceable to results/; anything fitted from data that
   touches validation or test; a second definition of the seed or label map; tracked files under
   data/ or models/, or any secret in the history; phrasing claiming novelty or saying a model
   "thinks", "understands", "focuses on" or "decides because of"; experiments beyond E1-E9; tests
   that assert nothing; hard-coded values in the website.

Fix nothing yet. Report first.
```

Run the audit again the night before submission.

**Commit:** `docs: reproducibility README` then `chore: pre-submission audit fixes`

---

### S9 — Optional: live inference

Only if sessions 1 to 8 are finished and committed. Cut this first.

```
Read CLAUDE.md and section 8 of the project plan. Write service/app.py: FastAPI, both models loaded
once at startup, POST /predict taking {"text": str} and returning per pipeline the label,
probability and word-level scores in the explainers' schema, plus GET /health. Reuse src/. Add
service/requirements.txt and a Dockerfile for a Hugging Face Space on free CPU.

Then wire the site: on user-typed text call the service; after 3 seconds show "Waking the model,
about 30 seconds"; on timeout or error fall back to precomputed and change the badge to "Live
analysis unavailable — showing saved examples". Never show a precomputed result under a live badge.

Test /predict with one word, 5000 words, an empty string, emoji, and non-English characters. None
may return a 500.
```

---

## 5. Prompts to never give

| Do not say | Why |
|---|---|
| "Fill in the results table" | It produces plausible numbers and everything downstream becomes fiction |
| "Build the website" | Too large. Four mediocre components and no idea what is in them |
| "Just make the test pass" | The fix becomes the assertion and the bug survives |
| "Add a few more models" | Scope creep, and an unfair comparison is worse than a small one |
| "Explain what the model is thinking" | Wrong framing, and it leaks into your report and your viva |
| "Fix all the errors" | One at a time, each diagnosed. Batched fixes hide causes |
| "It still doesn't work, try again" | Paste the traceback and ask for a diagnosis first |

---

## 6. Rhythm

Open with the three-line status prompt. Run one session. Plan, review, implement, test, read the
diff, commit. Close with the status-update prompt, push, `/clear`.

If you are stuck for more than 45 minutes, stop, write down what you tried, and move to the next
independent step. Section 7 of the project plan has the troubleshooting table; nearly every failure
this project produces is in it.

**Weekly, one question:** could you defend every line committed this week without saying "Claude
wrote that"? If not, that is what to fix before writing more code.
