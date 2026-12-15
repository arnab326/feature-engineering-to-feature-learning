# Data contract: `web/public/data/`

The website reads these files and types no number of its own. They are written only by
`python -m src.export_demo`, from `results/`. Never edit them by hand.

## Rules for every file

- Every file has `status`: `"measured"` or `"not_measured"`. A `not_measured` file has no other
  field, and the site must say "not measured", never show zero.
- `null` means there is no value (the reason is given per field). It is never zero.
- Every comparison metric sits beside its baseline in the same record. Show them together.
- A missing required source stops the export. Only the audit may be absent.
- Attribution scores are measurements of how the output changed or what it was sensitive to. They
  are not a model's reasoning.

## `meta.json`

| Field | Meaning |
|---|---|
| `status` | always `"measured"` |
| `source` | how the files were made, and from which commit |
| `generated_at` | commit time of that commit (ISO 8601), not the clock time of the run |
| `git_commit` | hash of the commit whose `results/` were read |
| `seed` | the project seed |
| `labels.sentiment`, `labels.ag_news` | label number (as a string) → class name |
| `files.<name>` | the `status` of each other file |
| `runs[]` | one per trained model: `experiment`, `dataset`, `model`, `seed` (13 only), `base_model`, `device`, `log` (the run log read), `log_committed_at` (date that log was last committed, not the time of the run); `null` where the log does not say |
| `datasets.sentiment` | `results/dataset_summary.json` without its AG News part, fields below |
| `datasets.ag_news` | the AG News part of that file, fields below |

`datasets.sentiment`: `seed`, `source_commit`, `tokenizer`, `counts` (split → version → documents
per class, `total`, `majority_share`), `balance_note`, `lengths` (split → version → word and token
`median`, `p90`, `max`, and `truncated_percent` per maximum length), `duplicates`,
`inexact_original_ids`, `assertions`, `genre_words_train`.

`datasets.ag_news`: `seed`, `source`, `source_commit`, `tokenizer`, `subset_rule`, `cleaning`
(our repair of the source text), `counts`, `lengths`, `duplicates`, `assertions`.

## `accuracy.json`

`sentiment` is a list, one row per model, test version and metric.

| Field | Meaning |
|---|---|
| `experiment`, `model` | E1 `linear_unigram`, E2 `linear_bigram`, E3 `distilbert` |
| `version` | `original` or `revised` test set |
| `metric` | `accuracy` or `macro_f1` |
| `n_seeds`, `seeds` | how many seeds, and which (a space-separated string) |
| `mean`, `std_sample` | across seeds; `std_sample` is `null` with one seed |
| `baseline_majority_class` | the score of always predicting the commonest training class |
| `seed_intervals[]` | accuracy only, empty for macro-F1: `seed`, `ci95_low`, `ci95_high`, the 95% interval of that seed's test accuracy |

`ag_news` is a list, one row per metric, on the AG News test subset, one seed.

| Field | Meaning |
|---|---|
| `experiment`, `model`, `version`, `seed`, `metric` | as above |
| `value` | the score |
| `baseline_majority_class` | as above |
| `ci95_low`, `ci95_high` | 95% interval, for accuracy only; `null` for macro-F1 |
| `n_documents` | test documents |

## `rq4.json`

`datasets.sentiment` and `datasets.ag_news` have the same fields. They compare the chi-square words
(training split only) with attributions on a sample of test documents.

| Field | Meaning |
|---|---|
| `headline` | the method to show first |
| `entries_used` | which document versions were explained |
| `min_documents` | a word must occur in this many explained documents to be compared |
| `ks` | the values of k |
| `chance` | how the chance overlap is computed |
| `validity_check` | sentiment: agreement with the engineered pipeline's coefficients (`whole_vocabulary` and `selected_terms`, each with `n_terms`, `spearman`; `selected_terms` also `n_not_in_e2_vocabulary`, `sign_agreement`; `floor`, `passed`). AG News: only `skipped`, with the reason |
| `methods.<method>` | `integrated_gradients` and `occlusion` |
| `methods.<method>.n_documents`, `n_selected_terms`, `shared_vocabulary_size` | sizes of what was compared |
| `methods.<method>.spearman` | rank correlation between chi-square and mean absolute attribution over the shared words. No significance test was run |
| `methods.<method>.top_k[]` | `k`, `overlap` (shared share of the two top-k lists), `chance` |
| `methods.<method>.words[]` | `term`, `chi2`, `chi2_rank`, `mean_abs_attribution`, `attribution_rank`, `documents` |
| `chi2.statistic`, `chi2.ranking` | how the words were scored and ordered |
| `chi2.n_documents`, `chi2.vocabulary_size`, `chi2.top_per_class` | training documents, words scored, words kept per class |
| `chi2.terms[]` | `term`, `class`, `label`, `chi2`, `rank`, `documents_with_term`, `documents_with_term_in_class` |

## `probing.json`

A probe shows that a property is linearly decodable, not that the model uses it.

| Field | Meaning |
|---|---|
| `setup.documents` | which reviews were probed; the fine-tuned model was trained on them |
| `setup.probe_split` | `train` and `test` sizes of the probe, `stratified_on` |
| `setup.variants` | what `pretrained` and `finetuned` are |
| `setup.hidden_states`, `setup.properties`, `setup.thirds`, `setup.probe`, `setup.baselines` | the method, in words |
| `rows[]` | one per variant, layer and property |
| `rows[].variant` | `pretrained` or `finetuned` |
| `rows[].layer` | 0 is the embedding output, then the six transformer layers |
| `rows[].property` | `length`, `depth` or `sentiment` |
| `rows[].accuracy` | probe accuracy |
| `rows[].majority` | majority-class baseline |
| `rows[].control_accuracy` | the same probe on shuffled labels |
| `rows[].selectivity` | `accuracy` minus `control_accuracy` |

## `concepts.json`

Sparse autoencoders on the AG News model: a simplified adaptation of Le Bail et al. (2026).

| Field | Meaning |
|---|---|
| `dataset`, `split`, `seed`, `n_documents` | what was analysed |
| `encoder` | sentence encoder used for ConceptSim |
| `top_words`, `min_word_documents`, `activation_rule` | our choices |
| `concept_sim_source` | ConceptSim is from the paper, not ours |
| `saes[].name`, `saes[].main` | run name; `main` marks the run to show first |
| `saes[].settings` | `model`, `k`, `m`, `gamma`, `recon_weight`, `lambda_cls`, `sparse_weight`, `aux_weight`, `aux_k`, `dead_after`, `lr`, `final_lr_ratio`, `batch_size`, `epochs`, `seed`; all our choices |
| `saes[].racc` | `agreement_with_model` with `agreement_with_model_baseline_majority`; `accuracy` with `accuracy_baseline_full_model` |
| `saes[].full_reconstruction_agreement` | agreement with the model when all latents are kept |
| `saes[].summary` | `n_concepts`, `n_never_active`, then the mean of each metric and baseline below, each with `<name>_n`, the number of concepts averaged |
| `saes[].concepts` | 20 records for `classifsae_lambda1` and `topk`; `null` for the sensitivity runs |

One concept record:

| Field | Meaning |
|---|---|
| `name` | from `docs/concept_names.json`, written by Claude from the enriched words and five activating examples, not by the author; `null` when never active. A label, not a measurement |
| `id` | latent number |
| `n_active` | documents where it is active; 0 means its metrics are `null` |
| `dominant_class`, `dominant_class_share` | class predicted most often among those documents, and its share; `dominant_class_share` is absent when never active |
| `flip_rate`, `flip_rate_baseline_random_latent` | share of predictions that change without this concept, and without a random active latent |
| `n_flipped`, `n_baseline_documents` | the counts behind them |
| `concept_sim`, `concept_sim_baseline_random_documents` | similarity of the activating documents, and of random documents |
| `enriched_words[]` | `word`, `log_odds`, `active_documents`, `other_documents` |
| `chi2_overlap`, `chi2_overlap_baseline_chance`, `chi2_overlap_baseline_other_classes` | share of the enriched words among the dominant class's chi-square words, and its two baselines |
| `examples[]` | `id`, `activation`, `predicted` and `gold` (label numbers), `text` |

Read with these limits: most concepts are of one class, so the ConceptSim baseline (documents of
any class) is weak; several TopK concepts have nearly the same words; TopK's 20 are the most active
latents and ClassifSAE's 20 are designated, so the two are not like for like; M was changed because
of the dead-latent count.

## `audit.json`

F10 was not run, so this is `{"status": "not_measured"}`. If `results/audit.json` ever exists, the
file becomes `status: "measured"` with that content under `results`.

## `examples.json`

`examples[]`: six sentiment test reviews, drawn with the project seed from the 20 fixed documents,
three per label.

| Field | Meaning |
|---|---|
| `id` | document id |
| `edit_spans` | word positions of the original that the human replaced or deleted |
| `original`, `revised` | the two versions, each with `text`, `label` (true class), `tokens` (words) and `models` |
| `models.linear_bigram`, `models.distilbert` | `method`, `predicted`, `confidence`, `scores` |
| `scores` | one per word, toward the predicted class; `null` for words past the model's length limit |

`invented_word`: `text`, `word` (made up), `word_positions`, `tfidf_features_containing_word`,
`distilbert_subwords`, and `models` as above, each also with its own `tokens`.

## `explanations.json`

Means over the 20 fixed documents (original version).

| Field | Meaning |
|---|---|
| `edit_overlap[]` | `model`, `method`, `k`, `overlap` (E7), `chance`, `n_documents` |
| `faithfulness[]` | `model`, `method`, `k_label`, `comprehensiveness`, `sufficiency` (E8), `n_documents` |

In `faithfulness`, rows with `method` `random` are the baseline for the same model and `k_label`.
