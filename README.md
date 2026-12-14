# From Feature Engineering to Feature Learning: An Interpretability Study of Deep NLP Models

A bachelor's dissertation project that builds one film-review sentiment classification task twice,
once with hand-engineered features (TF-IDF over unigrams and bigrams with logistic regression) and
once with learned representations (a fine-tuned DistilBERT), and compares the two on held-out
accuracy, on robustness to reviews that humans minimally edited so the correct label flips, and on
how each model's token-level attributions line up with those human edits. The data is the sentiment
half of `acmi-lab/counterfactually-augmented-data` (Apache-2.0), built on the IMDb reviews of Maas
et al. (2011). This is a reproduction plus a small extension, not novel research.
