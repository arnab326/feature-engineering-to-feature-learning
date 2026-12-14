"""Tests for src/occlusion.py with a pipeline fitted here and a tiny random DistilBERT; nothing is downloaded."""

from pathlib import Path

import joblib
import numpy as np
import pytest

from src import explain_linear, explain_transformer, occlusion, train_linear
from tests.conftest import TINY_MAX_LENGTH
from tests.test_explain_linear import DOCUMENTS, TRAIN


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    """Return a directory holding a small fitted bigram pipeline as linear_bigram.joblib."""
    texts, labels = zip(*TRAIN)
    joblib.dump(train_linear.build_pipeline((1, 2), 1.0).fit(list(texts), list(labels)), tmp_path / "linear_bigram.joblib")
    return tmp_path


def test_deleting_a_word_never_joins_its_neighbours() -> None:
    """Return nothing; the words left are the original words minus the deleted one."""
    text = "Don't miss it -- a 10/10 film!"
    for index, span in enumerate(explain_linear.word_spans(text)):
        left = occlusion.delete_word(text, span)
        words = [text[s:e] for s, e in explain_linear.word_spans(text)]
        assert [left[s:e] for s, e in explain_linear.word_spans(left)] == words[:index] + words[index + 1 :]


@pytest.mark.parametrize("text", DOCUMENTS)
def test_linear_scores_match_a_recomputation(models_dir: Path, text: str) -> None:
    """Return nothing; each score is the predicted-class probability drop when that word is deleted."""
    predict_proba, read_until = occlusion.load_predictor("linear_bigram", models_dir)
    result = occlusion.explain_document(predict_proba, text, read_until(text), "linear_bigram")
    pipeline = joblib.load(models_dir / "linear_bigram.joblib")
    full = pipeline.predict_proba([text])[0]
    predicted = int(pipeline.predict([text])[0])
    assert result["predicted"] == predicted and result["proba"] == pytest.approx(full[predicted])
    for span, score in zip(explain_linear.word_spans(text), result["scores"]):
        expected = full[predicted] - pipeline.predict_proba([occlusion.delete_word(text, tuple(span))])[0][predicted]
        assert score == pytest.approx(expected, abs=1e-12)


def test_same_words_as_the_linear_explanation(models_dir: Path) -> None:
    """Return nothing; occlusion and the exact linear explanation share the word list and prediction."""
    pipeline = joblib.load(models_dir / "linear_bigram.joblib")
    predict_proba, _ = occlusion.load_predictor("linear_bigram", models_dir)
    for text in DOCUMENTS:
        exact = explain_linear.explain_document(pipeline, text)
        result = occlusion.explain_document(predict_proba, text)
        assert {"tokens", "scores", "predicted", "proba"} <= set(result)
        assert result["tokens"] == exact["tokens"] and result["predicted"] == exact["predicted"]


def test_words_past_read_until_score_none() -> None:
    """Return nothing; unread words are not re-predicted and score None."""
    calls = []

    def fake(texts):
        calls.extend(texts)
        return np.array([[0.2, 0.8] if "good" in t else [0.6, 0.4] for t in texts])

    result = occlusion.explain_document(fake, "good film here", read_until=5)
    assert result["scores"] == [pytest.approx(0.4), None, None]
    assert result["meta"]["truncated"] and len(calls) == 2


def test_transformer_occlusion_matches_ig_words_and_truncation(tiny_dir: Path) -> None:
    """Return nothing; the deep model gets the same words as IG, and unread words score None."""
    predict_proba, read_until = occlusion.load_predictor(tiny_dir.name, tiny_dir.parent)
    model, tokenizer = explain_transformer.load_model(tiny_dir)
    short = "Don't, a good film!"
    result = occlusion.explain_document(predict_proba, short, read_until(short))
    ig = explain_transformer.explain_document(model, tokenizer, short, n_steps=5)
    assert result["tokens"] == ig["tokens"] and result["predicted"] == ig["predicted"]
    assert result["proba"] == pytest.approx(ig["proba"], abs=1e-6) and None not in result["scores"]
    long = " ".join(["good"] * 20)
    scores = occlusion.explain_document(predict_proba, long, read_until(long))["scores"]
    assert None not in scores[: TINY_MAX_LENGTH - 2] and scores[TINY_MAX_LENGTH - 2 :] == [None] * (22 - TINY_MAX_LENGTH)


def test_two_runs_are_identical(tiny_dir: Path) -> None:
    """Return nothing; occlusion is deterministic."""
    predict_proba, _ = occlusion.load_predictor(tiny_dir.name, tiny_dir.parent)
    assert occlusion.explain_document(predict_proba, "a dull plot") == occlusion.explain_document(predict_proba, "a dull plot")


def test_explainer_matches_explain_with(models_dir: Path) -> None:
    """Return nothing; the single-text explainer used for E6 gives what explain_with gives."""
    explain = occlusion.explainer("linear_bigram", models_dir)
    assert [explain(t) for t in DOCUMENTS] == occlusion.explain_with("linear_bigram", DOCUMENTS, models_dir)
