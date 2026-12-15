# From Feature Engineering to Feature Learning: An Interpretability Study of Deep NLP Models

## What this is

This repository builds one film-review sentiment task twice, once with hand-engineered TF-IDF features and logistic regression and once with a fine-tuned DistilBERT, and compares the two on held-out accuracy, on reviews that humans minimally edited so the label flips, and on what each model's token-level attributions point at. It is a reproduction plus a small extension, not novel research: testing attributions against counterfactual edits follows Kaushik et al. (2021), and the sparse-autoencoder arm is a simplified adaptation of Le Bail et al. (2026). Phase 2 adds chi-square comparisons against attributions on the sentiment and AG News data, linear probes on the hidden states, and sparse-autoencoder concepts on AG News, shown on the FeatureLens website in `web/`.

## Datasets

| Name | Source | Licence | How it is obtained | Split sizes |
|---|---|---|---|---|
| Sentiment: `acmi-lab/counterfactually-augmented-data`, built on the IMDb reviews of Maas et al. (2011) | <https://github.com/acmi-lab/counterfactually-augmented-data> at commit `6f232a1d2a11462a30ce08fb4825b734ab30828e` | Apache-2.0 (the `LICENSE` file is fetched with the data) | `python -m src.data --download` fetches the raw files into `data/raw/` (git-ignored) | train 1,707; dev 245; test 488. Each split has an original and a revised version of the same size. |
| AG News: `fancyzhx/ag_news` (Zhang et al., 2015) | <https://huggingface.co/datasets/fancyzhx/ag_news> at revision `eb185aade064a813bc0b7f42de02595523103ca4` | [INSERT] (the licence field in the cached dataset info is empty) | `python -m src.data --download --dataset ag_news` fetches the pinned revision into `data/raw/ag_news/` (git-ignored) | train 10,000 and dev 2,000, both drawn from the official training split with no overlap; test 2,000 from the official test split |

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the experiments

Run from the repository root, in this order. Commands marked *(test set)* read a test set.

- `python -m src.data --download` — writes the raw sentiment files to `data/raw/` (git-ignored).
- `python -m src.data --check` — runs the pairing and leakage assertions; writes `results/dataset_summary.json` and `results/data_run_log.json`.
- E1, E2: `python -m src.train_linear` (`--seed 21`, `--seed 42` for E5) — writes fitted models to `models/` (git-ignored), `results/metrics_linear_*.json` and `results/train_linear_run_log*.json`.
- E3: `python -m src.train_transformer` (`--seed 21`, `--seed 42` for E5; run on Colab with `notebooks/03_colab_train.ipynb`) — writes `models/distilbert*/` (git-ignored), `results/metrics_distilbert*.json` and `results/train_transformer_run_log*.json`.
- E4, E5: `python -m src.evaluate --all` *(test set)* — writes `results/metrics.csv`, `results/metrics_summary.csv`, `results/evaluate_run_log.json` and `results/figures/confusion_*.png`.
- E6 selection: `python -m src.data --select` — writes `results/e6_documents.json` (labels and texts only, no model) and `results/select_documents_run_log.json`.
- E6: `python -m src.explain_linear --e6` *(test set)* — writes `results/explanations/e6_linear_bigram.json`, `results/explanations/linear_bigram_global_top25.json`, `results/figures/linear_bigram_global_top25.png` and `results/explain_linear_e6_run_log.json`.
- E6: `python -m src.explain_transformer --e6` *(test set)* — writes `results/explanations/e6_ig_distilbert_pad_steps50.json` and `results/explain_transformer_e6_run_log.json`.
- E6: `python -m src.occlusion --e6` *(test set)* — writes `results/explanations/e6_occlusion_linear_bigram.json`, `results/explanations/e6_occlusion_distilbert.json` and `results/occlusion_e6_run_log.json`.
- E7: `python -m src.overlap` *(test set)* — writes `results/overlap.csv` and `results/overlap_run_log.json`.
- E8: `python -m src.faithfulness` *(test set)* — writes `results/faithfulness.csv`, `results/figures/faithfulness_comprehensiveness.png`, `results/figures/faithfulness_sufficiency.png` and `results/faithfulness_run_log.json`.
- E9: `python -m src.explain_transformer --e6 --n-steps 200` *(test set)*, then `python -m src.stability` — writes `results/explanations/e6_ig_distilbert_pad_steps200.json`, `results/stability.csv` and `results/stability_run_log.json`.
- Error analysis (approved, outside E1 to E9): `python -m src.error_analysis --predict` *(test set)* — writes `results/test_predictions.csv` and `results/error_analysis_predict_run_log.json`; then `python -m src.error_analysis` — writes `results/error_cells.csv`, `results/error_samples.md` and `results/error_analysis_run_log.json`.
- F0: `python -m src.data --download --dataset ag_news` — writes the AG News raw files to `data/raw/ag_news/` (git-ignored); `python -m src.data --check --dataset ag_news` writes its entry in `results/dataset_summary.json` and `results/data_run_log_ag_news.json`.
- F1: `python -m src.select --dataset sentiment` and `python -m src.select --dataset ag_news` — write `results/chi2_selected_sentiment.json`, `results/chi2_selected_ag_news.json`, `results/select_run_log_*.json` and `results/figures/chi2_*.png`.
- Sampled attributions (for F2 and F4; not in the section 6 list): `python -m src.explain_linear --sample 200`, `python -m src.explain_transformer --sample 200`, `python -m src.occlusion --sample 200`, and the last two again with `--dataset ag_news` (or `notebooks/04_colab_sample.ipynb`) *(test set)* — write `results/explanations/sample200_*.json` and their run logs.
- F2: `python -m src.rq4_overlap --dataset sentiment --sample 200` *(test set)* — writes `results/rq4_overlap_sentiment.json`, `results/figures/rq4_overlap_sentiment.png` and `results/rq4_overlap_run_log_sentiment.json`.
- F3: `python -m src.train_transformer --dataset ag_news` (run on Colab with `notebooks/05_colab_ag_news.ipynb`), then `python -m src.evaluate --all --dataset ag_news` *(test set)* — write `models/ag_news/` (git-ignored), `results/metrics_ag_news_distilbert.json`, `results/metrics_ag_news.csv`, `results/train_transformer_run_log_ag_news.json` and `results/evaluate_run_log_ag_news.json`.
- F4: `python -m src.rq4_overlap --dataset ag_news --sample 200` *(test set)* — writes `results/rq4_overlap_ag_news.json`, `results/figures/rq4_overlap_ag_news.png` and `results/rq4_overlap_run_log_ag_news.json`.
- F5: `python -m src.probe --variants pretrained finetuned` — writes `results/probing.csv`, `results/figures/probing_*.png` and `results/probing_run_log.json`.
- F6: `python -m src.sae --model topk --m 384` — writes `results/sae_training_topk.json` and `results/sae_training_topk_run_log.json`.
- F7: `python -m src.sae --model classifsae --m 384` — writes `results/sae_training_classifsae.json` and `results/sae_training_classifsae_run_log.json`; the λ sensitivity runs (0.1 and 10) are set with `--lambda-cls`.
- F8, F9: `python -m src.concepts` *(test set)* — writes `results/concepts.json` and `results/concepts_run_log.json`.
- F10: `python -m src.audit` — not run; skipped on 2026-12-15. No module or output exists, and the website shows the audit as not measured.
- Website data: `python -m src.export_demo` (needs a clean working tree) — writes `web/public/data/*.json` (see `docs/DATA_CONTRACT.md`) and `results/export_demo_run_log.json`.
- Tests: `pytest -q` — runs without downloading anything.

## What is in results/

| Filename | Written by | What it holds |
|---|---|---|
| `dataset_summary.json` | `src.data --check` (F0 adds the `ag_news` entry) | Split sizes and label counts, length statistics, duplicate and unchanged-revision ids, inexact originals, and the AG News subset rule and cleaning rule |
| `data_run_log.json`, `data_run_log_ag_news.json` | `src.data` | Run logs for the two dataset steps |
| `length_histogram.png` | `src.data` | Token-length histogram of the training split |
| `e6_documents.json` | `src.data --select` (E6) | The 20 fixed test documents, ten per label, with original and revised text; used by E6 to E9 and the export |
| `select_documents_run_log.json` | `src.data --select` | Run log for the E6 selection |
| `metrics_linear_unigram.json` | E1 | E1 metrics and settings on the train, dev and test splits, original and revised |
| `metrics_linear_bigram.json`, `metrics_linear_bigram_seed21.json`, `metrics_linear_bigram_seed42.json` | E2 | E2 metrics and settings for each seed |
| `metrics_distilbert.json`, `metrics_distilbert_seed21.json`, `metrics_distilbert_seed42.json` | E3 | E3 metrics and settings for each seed |
| `train_linear_run_log.json`, `train_linear_run_log_seed21.json`, `train_linear_run_log_seed42.json` | E1, E2 | Configuration, seed and wall-clock time |
| `train_transformer_run_log.json`, `train_transformer_run_log_seed21.json`, `train_transformer_run_log_seed42.json` | E3 | Configuration, seed, device and wall-clock time |
| `metrics.csv` | E4 (`evaluate --all`) | Every model, split and version, with the McNemar cells for E2 against E3 within one seed |
| `metrics_summary.csv` | E5 | Mean and sample standard deviation across seeds 13, 21 and 42 for E2 and E3 |
| `evaluate_run_log.json`, `evaluate_run_log_ag_news.json` | E4, E5, F3 | Run logs for the evaluation steps |
| `figures/confusion_<model>_<split>_<version>.png` | E4, E5; F3 for `ag_news_distilbert` | One confusion matrix per model, seed, split and version |
| `explanations/e6_linear_bigram.json` | E6 (`explain_linear --e6`) | E2's per-word contributions for the 40 E6 entries |
| `explanations/linear_bigram_global_top25.json`, `figures/linear_bigram_global_top25.png` | E6 (`explain_linear`) | E2's 25 largest coefficients in each direction |
| `explanations/e6_ig_distilbert_pad_steps50.json` | E6 (`explain_transformer --e6`) | E3 Integrated Gradients at 50 steps for the 40 E6 entries |
| `explanations/e6_ig_distilbert_pad_steps200.json` | E9 | The same attributions at 200 steps |
| `explanations/e6_occlusion_linear_bigram.json`, `explanations/e6_occlusion_distilbert.json` | E6 (`occlusion --e6`) | Occlusion scores for E2 and E3 on the same 40 entries |
| `explanations/*_dev_check.json` | `explain_transformer`, `occlusion` (without `--e6`) | Attributions for five validation reviews, as a consistency check |
| `explanations/invented_word.json` | `src.explain_example` | A worked example of the tokeniser on an invented word |
| `explanations/sample200_*.json` | `explain_linear`, `explain_transformer`, `occlusion` with `--sample 200` (F2, F4) | Attributions for the 200 sampled test reviews, sentiment and AG News |
| `overlap.csv` | E7 (`overlap`) | Edit-Overlap@5 and @10 for each document, model and method, with the chance baseline and counts |
| `faithfulness.csv`, `figures/faithfulness_comprehensiveness.png`, `figures/faithfulness_sufficiency.png` | E8 | Comprehensiveness and sufficiency at each k, with the random baseline |
| `stability.csv` | E9 (`stability`) | Per entry: Spearman correlation and Jaccard@10 between the 50- and 200-step attributions, with both convergence deltas |
| `test_predictions.csv` | error analysis (`--predict`) | E2 and E3 predictions and confidence on the original test set |
| `error_cells.csv` | error analysis | Counts for the four agreement cells: both correct, only E2, only E3, both wrong |
| `error_samples.md` | error analysis | Ten reviews per disagreement cell, with an empty `cause` column for hand annotation |
| `chi2_selected_sentiment.json`, `chi2_selected_ag_news.json` | F1 (`select`) | The top 50 chi-square terms per class, selected on the training split only |
| `figures/chi2_sentiment_*.png`, `figures/chi2_ag_news_*.png` | F1 | One chart per class of the selected terms |
| `rq4_overlap_sentiment.json`, `rq4_overlap_ag_news.json` | F2, F4 (`rq4_overlap`) | Chi-square against attributions: rank correlation and top-k overlap, each with its chance baseline |
| `figures/rq4_overlap_sentiment.png`, `figures/rq4_overlap_ag_news.png` | F2, F4 | Charts of the same comparison |
| `metrics_ag_news_distilbert.json`, `metrics_ag_news.csv` | F3 | AG News DistilBERT metrics on the train, dev and test splits, with the majority-class baseline |
| `figures/confusion_ag_news_distilbert_*.png` | F3 | Confusion matrices for the AG News model |
| `probing.csv` | F5 (`probe`) | Probe accuracy for each hidden state, property and variant, with the majority rate, the shuffled-label control and selectivity |
| `figures/probing_length.png`, `figures/probing_depth.png`, `figures/probing_sentiment.png` | F5 | Layer-wise probe charts |
| `sae_training_topk.json` | F6 (`sae --model topk`) | TopK sparse-autoencoder training summary: dead latents, variance unexplained, settings |
| `sae_training_classifsae.json` | F7 (`sae --model classifsae`) | ClassifSAE training summary for the λ values run, with the same measures |
| `concepts.json` | F8, F9 (`concepts`) | Concept metrics (RAcc, conditional flip rate, ConceptSim, enriched words) and chi-square overlap per concept, against their baselines |
| `*_run_log*.json` | every module | One run log per run: configuration, seed, and the device and wall-clock time where recorded (see Reproducibility) |

## The website

Live site: <https://featurelens-livid.vercel.app>

To build it locally, Node.js [INSERT] (version not recorded in the repository) and npm are needed:

```bash
cd web
npm install
npm test
npm run build    # static export to web/out/; copies the results files listed in web/lib/sources.json
npm run dev      # local development server
```

The site reads only `web/public/data/`. Its charts are hand-written SVG, and no number is typed into the site by hand.

## Reproducibility

| Item | Value |
|---|---|
| Python | 3.11.0 (local `.venv`) |
| Operating system | Windows 11 Home, build 10.0.26300 (local); Colab [INSERT] |
| Hardware | Local: NVIDIA GTX 1650, 4 GB VRAM (the logged local runs used `cpu`). Colab: Tesla T4 for fine-tuning and the sampled attributions logged as `cuda` |
| scikit-learn | 1.9.1 |
| pandas | 3.1.2 |
| numpy | 2.4.6 |
| matplotlib | 3.11.2 |
| transformers | 5.27.1 |
| torch | 2.15.0 |
| captum | 0.9.0 |
| datasets | 5.2.0 |
| statsmodels | 0.15.0 |
| joblib | 1.6.0 |
| pytest | 9.2.0 |
| spacy | 3.8.21 |
| en_core_web_sm | 3.8.0 (pinned by URL in `requirements.txt`) |

Wall-clock runtimes, read from the run logs in `results/`. A value of [INSERT] means the log has no runtime.

| Experiment | Run log | Device as logged | Seconds |
|---|---|---|---|
| E1, E2 (seed 13) | `train_linear_run_log.json` | not recorded | 1.6 |
| E1, E2 (seed 21) | `train_linear_run_log_seed21.json` | not recorded | 7.1 |
| E1, E2 (seed 42) | `train_linear_run_log_seed42.json` | not recorded | 7.4 |
| E3 (seed 13) | `train_transformer_run_log.json` | Tesla T4 | 166.2 |
| E3 (seed 21) | `train_transformer_run_log_seed21.json` | Tesla T4 | 210.8 |
| E3 (seed 42) | `train_transformer_run_log_seed42.json` | Tesla T4 | 212.8 |
| E4, E5 | `evaluate_run_log.json` | not recorded | [INSERT] |
| Data check (sentiment) | `data_run_log.json` | not recorded | [INSERT] |
| E6 selection | `select_documents_run_log.json` | not recorded | [INSERT] |
| E6, linear | `explain_linear_e6_run_log.json` | not recorded | [INSERT] |
| E6, Integrated Gradients (50 steps) | `explain_transformer_e6_run_log.json` | cpu | 922.5 |
| E6, occlusion | `occlusion_e6_run_log.json` | cpu | 1257.9 |
| E7 | `overlap_run_log.json` | not recorded | 0.8 |
| E8 | `faithfulness_run_log.json` | cpu | 357.0 |
| E9, Integrated Gradients (200 steps) | `explain_transformer_e6_steps200_run_log.json` | cpu | 1790.7 |
| E9, stability | `stability_run_log.json` | not recorded | 0.1 |
| Error analysis, predictions | `error_analysis_predict_run_log.json` | cpu | 76.8 |
| Error analysis, cells | `error_analysis_run_log.json` | cpu | 0.1 |
| Invented-word example | `explain_example_run_log.json` | cpu | 5.1 |
| Dev check, Integrated Gradients | `explain_transformer_run_log.json` | cpu | 24.7 |
| Dev check, occlusion | `occlusion_run_log.json` | cpu | 17.1 |
| F0, AG News data | `data_run_log_ag_news.json` | not recorded | [INSERT] |
| F1, chi-square (sentiment) | `select_run_log_sentiment.json` | not recorded | 3.3 |
| F1, chi-square (AG News) | `select_run_log_ag_news.json` | not recorded | 10.9 |
| F2, RQ4 (sentiment) | `rq4_overlap_run_log_sentiment.json` | not recorded | 3.9 |
| F2, sampled linear attributions | `explain_linear_sample200_run_log.json` | not recorded | [INSERT] |
| F2, sampled Integrated Gradients | `explain_transformer_sample200_run_log.json` | cuda | 147.2 |
| F2, sampled occlusion | `occlusion_sample200_run_log.json` | cuda | 308.1 |
| F3, AG News fine-tune | `train_transformer_run_log_ag_news.json` | Tesla T4 | 823.9 |
| F3, AG News evaluation | `evaluate_run_log_ag_news.json` | not recorded | [INSERT] |
| F4, RQ4 (AG News) | `rq4_overlap_run_log_ag_news.json` | not recorded | 3.0 |
| F4, sampled Integrated Gradients | `explain_transformer_ag_news_sample200_run_log.json` | cpu | 541.3 |
| F4, sampled occlusion | `occlusion_ag_news_sample200_run_log.json` | cpu | 200.0 |
| F5, probing | `probing_run_log.json` | cpu | 30.6 |
| F6, TopK sparse autoencoder | `sae_training_topk_run_log.json` | cpu | 541.3 |
| F7, ClassifSAE | `sae_training_classifsae_run_log.json` | cpu | 1551.3 |
| F8, F9, concepts | `concepts_run_log.json` | not recorded | 44.9 |
| Website export | `export_demo_run_log.json` | not recorded | 0.4 |
| F10, shortcut audit | none | not run | not run |

Seeds are set from `SEED` and `SEEDS` in `src/config.py`. E2 is identical at every seed because the `lbfgs` solver has no random step.
