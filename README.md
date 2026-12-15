# From Feature Engineering to Feature Learning: An Interpretability Study of Deep NLP Models

A bachelor's dissertation project that builds one film-review sentiment classification task twice,
once with hand-engineered features (TF-IDF over unigrams and bigrams with logistic regression) and
once with learned representations (a fine-tuned DistilBERT), and compares the two on held-out
accuracy, on robustness to reviews that humans minimally edited so the correct label flips, and on
how each model's token-level attributions line up with those human edits. The data is the sentiment
half of `acmi-lab/counterfactually-augmented-data` (`Apache-2.0`), built on the IMDb reviews of Maas
et al. (2011). This is a reproduction plus a small extension, not novel research.

A second phase adds three further looks at the same question: chi-square-selected words against
transformer attributions (the contribution), linear probes on the hidden states, and sparse
autoencoders on the AG News topic dataset (`fancyzhx/ag_news`; Zhang et al., 2015). The results are
shown on a static website, FeatureLens, in `web/`.

This README contains no result values. Every figure lives in a file under `results/` written by a
script in this repository; the tables and charts below are links to those files.

## What is compared

| | the engineered pipeline | the deep model |
|---|---|---|
| Experiments | E1 (unigrams), E2 (unigrams + bigrams) | E3 |
| Vectorization | TF-IDF, fitted on the training split only, inside a scikit-learn `Pipeline` | DistilBERT's tokeniser and learned representations |
| Classifier | logistic regression, `C` chosen on validation macro-F1 | fine-tuned DistilBERT, best epoch chosen on validation macro-F1 |
| Post-hoc attribution | exact per-word contributions; occlusion | Integrated Gradients; occlusion |

Both pipelines do vectorization; what differs is whether a person designed the features (feature
engineering) or a model fitted them to data (a learned representation). Attention is a mechanism
inside the transformer and is not used as an explanation here.

Two test sets are used: the **original test set** (the unedited held-out reviews) and the **revised
test set** (their human-edited counterparts, edited so that the correct label flips). The revised test set is a
second test set, not a validation set: nothing is chosen on either.

## Data

```bash
python -m src.data --download   # fetch the raw files into data/raw/ (git-ignored)
python -m src.data --check      # pairing and leakage assertions
```

Raw columns are `Sentiment` and `Text` (plus `batch_id` in the paired files). Known quirks, with
ids and counts in [`results/dataset_summary.json`](results/dataset_summary.json):

- a few originals are not exact entries in the paired files, and one paired entry in the training
  split holds an unrelated text in place of its original;
- some revisions are identical to their original, and one original is shared between the training
  and validation splits. Nothing has been dropped.

`data/`, `models/`, `.venv/`, `.env` and any weights file (`*.pt`, `*.bin`, `*.safetensors`,
`*.joblib`) are never committed.

## Setup

Python `3.11`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

## Reproducing the results

Run from the repository root, in this order. Commands marked **test** read a test set; each was run
once, after every choice had been made on validation data, and its outputs are committed. Every
script prints its configuration and writes a run log (`results/*_run_log.json`, which also records
its runtime) next to its outputs. Re-running overwrites; filenames never carry a timestamp.

| Step | Command | Writes | Test |
|---|---|---|---|
| Data check | `python -m src.data --check` | `results/dataset_summary.json` | |
| E1, E2 | `python -m src.train_linear` (add `--seed 21`, `--seed 42` for E5) | `models/linear_*.joblib`, `results/metrics_linear_*.json` | |
| E3 | `notebooks/03_colab_train.ipynb` on a GPU, or `python -m src.train_transformer` (add `--seed` for E5) | `models/distilbert*/`, `results/metrics_distilbert*.json` | |
| E4, E5 | `python -m src.evaluate --all` | `results/metrics.csv`, `results/metrics_summary.csv`, `results/figures/confusion_*.png` | **test** |
| E6 selection | `python -m src.data --select` | `results/e6_documents.json` | labels and texts only |
| E6 | `python -m src.explain_linear --e6`, `python -m src.explain_transformer --e6`, `python -m src.occlusion --e6` | `results/explanations/e6_*.json`, `results/explanations/linear_bigram_global_top25.json` | **test** |
| E7 | `python -m src.overlap` | `results/overlap.csv` | **test** |
| E8 | `python -m src.faithfulness` | `results/faithfulness.csv`, `results/figures/faithfulness_*.png` | **test** |
| E9 | `python -m src.explain_transformer --e6 --n-steps 200`, then `python -m src.stability` | `results/explanations/e6_ig_distilbert_pad_steps200.json`, `results/stability.csv` | **test** |
| Error analysis | `python -m src.error_analysis --predict`, then `python -m src.error_analysis` | `results/test_predictions.csv`, `results/error_cells.csv`, `results/error_samples.md` | **test** |
| Invented-word example | `python -m src.explain_example` | `results/explanations/invented_word.json` | |
| AG News data | `python -m src.data --download --dataset ag_news` | `results/dataset_summary.json` | |
| F1 chi-square | `python -m src.select --dataset sentiment` (and `--dataset ag_news`) | `results/chi2_selected_*.json` | |
| F3 | `notebooks/05_colab_ag_news.ipynb` on a GPU, or `python -m src.train_transformer --dataset ag_news` | `models/ag_news/`, `results/metrics_ag_news*` | **test** |
| Sampled attributions | `notebooks/04_colab_sample.ipynb`, or the three explanation modules with `--sample 200` (add `--dataset ag_news` for the news files) | `results/explanations/sample200_*.json` | **test** |
| F2, F4 | `python -m src.rq4_overlap --dataset sentiment --sample 200` (and `--dataset ag_news`) | `results/rq4_overlap_*.json` | **test** |
| F5 | `python -m src.probe --variants pretrained finetuned` | `results/probing.csv`, `results/figures/probing_*.png` | |
| F6, F7 | `python -m src.sae --model topk --m 384`, `python -m src.sae --model classifsae --m 384` | `results/sae_training_*.json` | |
| F8, F9 | `python -m src.concepts` | `results/concepts.json` | **test** |
| Website data | `python -m src.export_demo` (needs a clean working tree) | `web/public/data/*.json`, described in `docs/DATA_CONTRACT.md` | |

Without `--e6`, the three explanation modules explain five validation reviews only, as a check.
E3 was trained on Colab (`notebooks/03_colab_train.ipynb`); cloning the private repository there
needs a read-only token.

## Experiments

| ID | Experiment | Results |
|---|---|---|
| E1 | TF-IDF unigrams + logistic regression | [`metrics.csv`](results/metrics.csv) |
| E2 | TF-IDF unigrams + bigrams + logistic regression | [`metrics.csv`](results/metrics.csv), [top-25 coefficients](results/explanations/linear_bigram_global_top25.json) |
| E3 | Fine-tuned DistilBERT | [`metrics.csv`](results/metrics.csv) |
| E4 | E2 and E3 on the revised test set, with McNemar's test | [`metrics.csv`](results/metrics.csv) |
| E5 | Seeds 13, 21 and 42 for E2 and E3: mean and sample standard deviation | [`metrics_summary.csv`](results/metrics_summary.csv) |
| E6 | Attributions for both models on 20 fixed test documents, original and revised | [`results/explanations/`](results/explanations/) |
| E7 | Edit-Overlap@5 and @10, with a chance baseline | [`overlap.csv`](results/overlap.csv) |
| E8 | Comprehensiveness and sufficiency at four values of k, with a random baseline | [`faithfulness.csv`](results/faithfulness.csv) |
| E9 | Integrated Gradients stability: n_steps 50 vs 200 | [`stability.csv`](results/stability.csv) |
| Error analysis | Where E2 and E3 disagree on the original test set | [`error_cells.csv`](results/error_cells.csv), [`error_samples.md`](results/error_samples.md) |
| F1 | Chi-square selection on binary term presence, training split only | [sentiment](results/chi2_selected_sentiment.json), [AG News](results/chi2_selected_ag_news.json) |
| F2, F4 | Chi-square against attributions, with chance overlap | [sentiment](results/rq4_overlap_sentiment.json), [AG News](results/rq4_overlap_ag_news.json) |
| F3 | DistilBERT fine-tuned on an AG News subset | [`metrics_ag_news.csv`](results/metrics_ag_news.csv) |
| F5 | Linear probes on the seven hidden states, with majority and control baselines | [`probing.csv`](results/probing.csv) |
| F6, F7 | TopK sparse autoencoder and a simplified ClassifSAE (after Le Bail et al., 2026) | [TopK](results/sae_training_topk.json), [ClassifSAE](results/sae_training_classifsae.json) |
| F8, F9 | Concept metrics and chi-square overlap per concept | [`concepts.json`](results/concepts.json) |
| F10 | Shortcut audit on social-media text | optional; not run |

### Figures

![E2: top-25 coefficients each way](results/figures/linear_bigram_global_top25.png)

![E8: comprehensiveness](results/figures/faithfulness_comprehensiveness.png)

![E8: sufficiency](results/figures/faithfulness_sufficiency.png)

Confusion matrices for every model, split and version are in [`results/figures/`](results/figures/).

## Method notes

- **Words.** Every explanation module scores the same units: maximal `\w+` spans of the review.
  Scores point toward the predicted class, so a positive score means the word supported the
  prediction.
- **E2 contributions** are exact: per-word contributions plus the intercept equal the decision
  value. A unigram's contribution is split over its occurrences, a bigram's half and half between
  its two words.
- **E3 Integrated Gradients** (Captum's `LayerIntegratedGradients` on the word-embedding layer),
  toward the predicted class's logit, with a [PAD] baseline that keeps [CLS] and [SEP], 50 steps,
  run on CPU. Subword scores are summed into words. DistilBERT reads the first 384 tokens; words
  past that point score `null` and are left out of every measure below.
- **Occlusion** deletes one word, predicts again, and records the drop in the predicted class's
  probability. The same code serves both models.
- **Edit spans (E7)** are the positions in the original review that the human replaced or deleted,
  from `difflib.SequenceMatcher` over the words (`autojunk` off). Edit-Overlap@k is the number of
  top-k words that are edit spans, divided by the smaller of k and the number of spans. The chance
  baseline is the expected value of the same quantity for k words drawn at random; it is exact
  (hypergeometric) and checked against seeded random draws on every run.
- **Faithfulness (E8)** follows DeYoung et al. (2020). Comprehensiveness is the drop in the
  predicted class's probability when the top-k words are removed; sufficiency is the drop when only
  the top-k words are kept. One helper deletes words from the text for both models and the full
  saved pipeline predicts again; features are never zeroed. The random baseline removes k randomly
  drawn words instead.
- **Stability (E9)** compares the 50-step and 200-step attributions per entry: the Spearman
  correlation of word scores, Jaccard@10 of the two top-10 sets, and both convergence deltas.

An attribution is a measurement of how sensitive the output was to each word, not a description of
reasoning. A plausible explanation (one that looks sensible to a person) need not be faithful (one
the output actually depends on); E7 measures the first kind of agreement and E8 the second.

## Reproducibility

- One seed for everything, `SEED` in `src/config.py`; E5 uses `SEEDS`. The label map is
  `LABELS = {0: "negative", 1: "positive"}`, also in `src/config.py`.
- E2 is identical at every seed, because the `lbfgs` solver has no random step; its spread across
  seeds is reported as zero for that reason.
- E3 was trained on a GPU, so retraining may not reproduce the weights bit for bit. Weights are kept
  locally only.
- Overlap, faithfulness, stability, error-analysis, invented-word and export outputs were each
  produced twice and found byte-identical. The E6 test-set explanations were produced once; their
  validation checks were byte-identical on repeat, and the 50-step Integrated Gradients file was
  recomputed for E9 and reproduced byte for byte.
- `meta.json` in `web/public/data/` records the commit the data was exported from and that commit's time,
  and the export refuses to run with uncommitted changes.

## Environment and runtimes

Developed on Windows 11 with Python `3.11`; library versions are pinned in `requirements.txt` and
`web/package.json`. Local hardware is an NVIDIA GTX 1650 (4 GB); fine-tuning ran on Colab. The
table is taken from the run logs; a log without a runtime is left out.

| Run log | Device in the log | Seconds |
|---|---|---|
| [`concepts_run_log.json`](results/concepts_run_log.json) | not recorded | 45 |
| [`error_analysis_predict_run_log.json`](results/error_analysis_predict_run_log.json) | cpu | 77 |
| [`error_analysis_run_log.json`](results/error_analysis_run_log.json) | cpu | 0 |
| [`explain_example_run_log.json`](results/explain_example_run_log.json) | cpu | 5 |
| [`explain_transformer_ag_news_sample200_run_log.json`](results/explain_transformer_ag_news_sample200_run_log.json) | cpu | 541 |
| [`explain_transformer_e6_run_log.json`](results/explain_transformer_e6_run_log.json) | cpu | 922 |
| [`explain_transformer_e6_steps200_run_log.json`](results/explain_transformer_e6_steps200_run_log.json) | cpu | 1791 |
| [`explain_transformer_run_log.json`](results/explain_transformer_run_log.json) | cpu | 25 |
| [`explain_transformer_sample200_run_log.json`](results/explain_transformer_sample200_run_log.json) | cuda | 147 |
| [`export_demo_run_log.json`](results/export_demo_run_log.json) | not recorded | 0 |
| [`faithfulness_run_log.json`](results/faithfulness_run_log.json) | cpu | 357 |
| [`occlusion_ag_news_sample200_run_log.json`](results/occlusion_ag_news_sample200_run_log.json) | cpu | 200 |
| [`occlusion_e6_run_log.json`](results/occlusion_e6_run_log.json) | cpu | 1258 |
| [`occlusion_run_log.json`](results/occlusion_run_log.json) | cpu | 17 |
| [`occlusion_sample200_run_log.json`](results/occlusion_sample200_run_log.json) | cuda | 308 |
| [`overlap_run_log.json`](results/overlap_run_log.json) | not recorded | 1 |
| [`probing_run_log.json`](results/probing_run_log.json) | cpu | 31 |
| [`rq4_overlap_run_log_ag_news.json`](results/rq4_overlap_run_log_ag_news.json) | not recorded | 3 |
| [`rq4_overlap_run_log_sentiment.json`](results/rq4_overlap_run_log_sentiment.json) | not recorded | 4 |
| [`sae_training_classifsae_run_log.json`](results/sae_training_classifsae_run_log.json) | cpu | 1551 |
| [`sae_training_topk_run_log.json`](results/sae_training_topk_run_log.json) | cpu | 541 |
| [`select_run_log_ag_news.json`](results/select_run_log_ag_news.json) | not recorded | 11 |
| [`select_run_log_sentiment.json`](results/select_run_log_sentiment.json) | not recorded | 3 |
| [`stability_run_log.json`](results/stability_run_log.json) | not recorded | 0 |
| [`train_linear_run_log.json`](results/train_linear_run_log.json) | not recorded | 7 |
| [`train_linear_run_log_seed21.json`](results/train_linear_run_log_seed21.json) | not recorded | 7 |
| [`train_linear_run_log_seed42.json`](results/train_linear_run_log_seed42.json) | not recorded | 7 |
| [`train_transformer_run_log.json`](results/train_transformer_run_log.json) | cuda (Tesla T4) | 166 |
| [`train_transformer_run_log_ag_news.json`](results/train_transformer_run_log_ag_news.json) | cuda (Tesla T4) | 824 |
| [`train_transformer_run_log_seed21.json`](results/train_transformer_run_log_seed21.json) | cuda (Tesla T4) | 211 |
| [`train_transformer_run_log_seed42.json`](results/train_transformer_run_log_seed42.json) | cuda (Tesla T4) | 213 |

## Limitations

- E6 to E9 use 20 test documents (10 per label, drawn with the project seed), so their averages
  carry wide uncertainty.
- DistilBERT reads 384 tokens; two of the 20 documents are longer, and their unread words are not
  scored.
- E2's accuracy on the revised test set is lower than on the original test set. Its original-set
  accuracy rules out an inverted label map, which a value near chance would otherwise suggest.
- The error-analysis samples are drawn from cells defined by test-set correctness. This is the one
  recorded exception to the rule that nothing is picked using test performance; the samples are for
  hand annotation only and are never used to choose, tune or select anything.
- The duplicated and unchanged reviews are kept; whether to drop them is an open decision.
- No significance test was run on the chi-square comparison, and its rank correlation has no
  measured chance baseline.
- The probes on the fine-tuned model use the reviews it was trained on.
- The autoencoder settings are ours; the number of latents was lowered because of dead latents. The
  concept names were written by Claude from the enriched words and examples; they are not measured.
- The AG News model was trained at one seed, and its best epoch was the last one allowed.

## Error-analysis annotation

[`results/error_samples.md`](results/error_samples.md) has one table per disagreement cell with an
empty `cause` column for hand annotation. Fill it in place and commit it. Once any cause is filled
in, `python -m src.error_analysis` refuses to overwrite the file.

## Repository layout

```
.
├── CLAUDE.md                  # project rules and current status
├── PROMPTS.md                 # the build sequence used during development
├── README.md
├── requirements.txt
├── src/                       # every computation; notebooks only import from here
│   ├── config.py              # SEED, SEEDS, LABELS and all paths
│   ├── data.py                # download, load, split, pairing and leakage checks, E6 selection
│   ├── train_linear.py        # E1, E2
│   ├── train_transformer.py   # E3
│   ├── evaluate.py            # E4, E5
│   ├── explain_linear.py      # E2 coefficients and per-word contributions
│   ├── explain_transformer.py # Integrated Gradients for E3
│   ├── occlusion.py           # occlusion for both models
│   ├── overlap.py             # E7
│   ├── faithfulness.py        # E8
│   ├── stability.py           # E9
│   ├── error_analysis.py      # where E2 and E3 disagree
│   ├── explain_example.py     # the invented-word example
│   └── export_demo.py         # results/ -> web/public/data/*.json
├── notebooks/                 # 01_data.ipynb, 03_colab_train.ipynb
├── tests/                     # pytest; nothing is downloaded
├── results/                   # committed CSV, JSON and PNG outputs
├── web/public/data/           # the website's data
├── data/raw/                  # git-ignored
└── models/                    # git-ignored
```

Phase 2 adds `src/select.py`, `src/rq4_overlap.py`, `src/probe.py`, `src/sae.py` and
`src/concepts.py`, and the website in `web/`. The inference service and the Streamlit fallback in
`CLAUDE.md` were not built.

## Website

```bash
cd web
npm install
npm test
npm run dev      # or: npm run build, which writes static files to web/out/
```

The site is a static export with hand-written SVG charts. It reads only `web/public/data/`. The
build copies the `results/` files listed in `web/lib/sources.json` into the site, so deploying it
publishes those files. It is deployed at
<https://featurelens-livid.vercel.app>; redeploy by building and publishing `web/out`. On Vercel, set the root directory to `web` and
allow files outside it. The animation is not built, so the site has no section for it.

## References

- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. and Potts, C. (2011). Learning Word
  Vectors for Sentiment Analysis. *ACL*.
- Kaushik, D., Hovy, E. and Lipton, Z. C. (2020). Learning the Difference that Makes a Difference
  with Counterfactually-Augmented Data. *ICLR*.
- Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019). DistilBERT, a distilled version of BERT:
  smaller, faster, cheaper and lighter. *arXiv* `1910.01108`.
- Sundararajan, M., Taly, A. and Yan, Q. (2017). Axiomatic Attribution for Deep Networks. *ICML*.
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R. and Wallace, B. C. (2020).
  ERASER: A Benchmark to Evaluate Rationalized NLP Models. *ACL*.
- Kokhlikyan, N. et al. (2020). Captum: A unified and generic model interpretability library for
  PyTorch. *arXiv* `2009.07896`.
- Kaushik, D., Setlur, A., Hovy, E. and Lipton, Z. C. (2021). Explaining the Efficacy of
  Counterfactually Augmented Data. *ICLR*.
- Zhang, X., Zhao, J. and LeCun, Y. (2015). Character-level Convolutional Networks for Text
  Classification. *NeurIPS*.
- Gao, L. et al. (2024). Scaling and Evaluating Sparse Autoencoders. *arXiv* `2406.04093`.
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks. *EMNLP*.
- Le Bail, M., Dentan, J., Buscaldi, D. and Vanier, S. (2026). Unveiling Decision-Making in LLMs
  for Text Classification: Extraction of influential and interpretable concepts with Sparse
  Autoencoders. *Findings of the ACL: EACL*, 2477–2504.

## Licence

The data is `Apache-2.0` (`acmi-lab/counterfactually-augmented-data`). A licence for the code has
not been chosen yet.
