"""Tests for src/explain_example.py with a pipeline fitted here and a tiny random DistilBERT; nothing is downloaded."""

from pathlib import Path

import pytest

from src import explain_example, explain_transformer
from tests.test_explain_linear import pipeline  # noqa: F401  (fixture: a fitted bigram pipeline)


def test_word_positions() -> None:
    """Return nothing; the invented word is the last word of the fixed text, and a missing word raises."""
    assert explain_example.word_positions(explain_example.TEXT, explain_example.WORD) == [9]
    with pytest.raises(ValueError, match="not a word"):
        explain_example.word_positions("a great film", "snorfled")


def test_known_word_is_refused(pipeline) -> None:  # noqa: F811
    """Return nothing; a word the vectoriser knows cannot serve as the invented word."""
    with pytest.raises(ValueError, match="in the TF-IDF vocabulary"):
        explain_example.tfidf_features_with(pipeline, "a great film", "great")


def test_unseen_word_has_no_feature_and_scores_zero(pipeline, tiny_dir: Path) -> None:  # noqa: F811
    """Return nothing; the linear model gives the unseen word nothing, and both explanations share its words."""
    model, tokenizer = explain_transformer.load_model(tiny_dir)
    text = "a good film, a dull snorfled plot"
    result = explain_example.explain_example(pipeline, model, tokenizer, text, "snorfled")
    assert result["tfidf_features_containing_word"] == []
    assert result["distilbert_subwords"] == tokenizer.tokenize("snorfled")
    linear, deep = result["explanations"]["linear_bigram"], result["explanations"]["distilbert"]
    position = result["word_positions"][0]
    assert linear["tokens"] == deep["tokens"] and linear["tokens"][position] == "snorfled"
    assert linear["scores"][position] == 0.0
    assert deep["meta"]["n_steps"] == explain_transformer.N_STEPS


def test_two_runs_are_identical(pipeline, tiny_dir: Path) -> None:  # noqa: F811
    """Return nothing; the example is deterministic."""
    model, tokenizer = explain_transformer.load_model(tiny_dir)
    text = "a good film, snorfled"
    first = explain_example.explain_example(pipeline, model, tokenizer, text, "snorfled")
    assert first == explain_example.explain_example(pipeline, model, tokenizer, text, "snorfled")
