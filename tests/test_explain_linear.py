"""Tests for src/explain_linear.py on a pipeline fitted here; nothing is downloaded."""

from pathlib import Path

import pytest

from src import explain_linear, train_linear

TRAIN = [
    ("a great film, truly great acting", 1),
    ("not good at all, a dull and boring plot", 0),
    ("I loved it, wonderful and moving", 1),
    ("awful film, not worth it", 0),
    ("great plot and good acting", 1),
    ("boring, dull, I hated it", 0),
]
DOCUMENTS = [
    "A great film. Great, GREAT acting!",  # repeats and case
    "not good at all; a dull plot",  # bigrams, a one-letter word
    "I loved it but the plot was not good",  # mixed
    "zzz qqq unseen words only",  # no features at all
    "great",  # a single feature
]


@pytest.fixture
def pipeline():
    """Return a bigram pipeline fitted on six short reviews."""
    texts, labels = zip(*TRAIN)
    return train_linear.build_pipeline((1, 2), 1.0).fit(list(texts), list(labels))


@pytest.mark.parametrize("text", DOCUMENTS)
def test_contributions_plus_intercept_equal_decision_function(pipeline, text: str) -> None:
    """Return nothing; the explanation is exact, both toward the predicted class and toward positive."""
    result = explain_linear.explain_document(pipeline, text)
    decision = float(pipeline.decision_function([text])[0])
    sign = 1 if result["predicted"] == 1 else -1
    assert sum(result["scores"]) + result["meta"]["intercept_toward_predicted"] == pytest.approx(sign * decision, abs=1e-6)
    assert sign * sum(result["scores"]) + result["meta"]["intercept"] == pytest.approx(decision, abs=1e-6)


def test_output_has_the_shared_format(pipeline) -> None:
    """Return nothing; keys, word list, prediction and probability match the pipeline."""
    text = DOCUMENTS[1]
    result = explain_linear.explain_document(pipeline, text)
    assert {"tokens", "scores", "predicted", "proba"} <= set(result)
    assert result["tokens"] == ["not", "good", "at", "all", "a", "dull", "plot"]
    assert len(result["scores"]) == len(result["tokens"])
    assert result["predicted"] == int(pipeline.predict([text])[0])
    assert result["proba"] == pytest.approx(pipeline.predict_proba([text])[0][result["predicted"]])


def test_words_that_are_not_features_score_zero(pipeline) -> None:
    """Return nothing; a one-letter word and unseen words get no contribution."""
    result = explain_linear.explain_document(pipeline, DOCUMENTS[1])
    assert result["scores"][result["tokens"].index("a")] == 0.0
    assert explain_linear.explain_document(pipeline, DOCUMENTS[3])["scores"] == [0.0] * 5


def test_single_feature_gets_tfidf_times_coefficient(pipeline) -> None:
    """Return nothing; with one feature the word's score is its tf-idf value times its coefficient."""
    vectoriser, classifier = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    index = vectoriser.vocabulary_["great"]
    expected = vectoriser.transform(["great"])[0, index] * classifier.coef_[0][index]
    result = explain_linear.explain_document(pipeline, "great")
    sign = 1 if result["predicted"] == 1 else -1
    assert result["scores"] == [pytest.approx(sign * expected, abs=1e-12)]


def test_unsupported_vectoriser_settings_are_refused(pipeline) -> None:
    """Return nothing; stop words would break the word alignment, so they raise."""
    texts, labels = zip(*TRAIN)
    pipeline.set_params(tfidf__stop_words="english").fit(list(texts), list(labels))
    with pytest.raises(ValueError):
        explain_linear.explain_document(pipeline, "not good at all; a dull plot")


def test_global_top_features_are_sorted_and_signed(pipeline, tmp_path: Path) -> None:
    """Return nothing; positives descend, negatives ascend, and the figure is written."""
    top = explain_linear.global_top_features(pipeline, n=3)
    positive = [row["coefficient"] for row in top["positive"]]
    negative = [row["coefficient"] for row in top["negative"]]
    assert positive == sorted(positive, reverse=True) and all(v > 0 for v in positive)
    assert negative == sorted(negative) and all(v < 0 for v in negative)
    assert explain_linear.global_figure(top, tmp_path / "top.png", "test").stat().st_size > 0


SELECTION = [
    {"id": 7, "label": 1, "revised_label": 0, "original": "a great film", "revised": "a dull film"},
    {"id": 3, "label": 0, "revised_label": 1, "original": "boring plot", "revised": "wonderful plot"},
]


def test_selection_explains_both_versions_in_order(pipeline) -> None:
    """Return nothing; each document gives an original then a revised entry, tagged and unchanged."""
    entries = explain_linear.explain_selection(lambda t: explain_linear.explain_document(pipeline, t), SELECTION)
    assert [(e["id"], e["version"], e["label"]) for e in entries] == [(7, "original", 1), (7, "revised", 0), (3, "original", 0), (3, "revised", 1)]
    direct = explain_linear.explain_document(pipeline, "a dull film")
    assert {k: entries[1][k] for k in direct} == direct
