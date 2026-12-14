"""Tests for src/faithfulness.py with a pipeline fitted here and a tiny random DistilBERT; nothing is downloaded."""

import json
import random
from pathlib import Path

import joblib
import numpy as np
import pytest

from src import faithfulness, occlusion, overlap
from tests.test_explain_linear import DOCUMENTS
from tests.test_occlusion import models_dir  # noqa: F401  (fixture: a fitted linear_bigram.joblib)

TEXT = "A great film, truly great acting!"  # words: A(0) great(1) film(2) truly(3) great(4) acting(5)


def test_remove_words_deletes_only_the_chosen_words() -> None:
    """Return nothing; the chosen words go, the rest stay in order, punctuation stays."""
    assert faithfulness.remove_words(TEXT, [1, 4]) == "A  film, truly  acting!"
    assert overlap.words(faithfulness.remove_words(TEXT, [1, 4])) == ["A", "film", "truly", "acting"]
    assert faithfulness.remove_words(TEXT, []) == TEXT
    assert overlap.words(faithfulness.remove_words(TEXT, range(6))) == []


def test_keep_words_is_the_complement() -> None:
    """Return nothing; keeping positions removes every other word."""
    assert faithfulness.keep_words(TEXT, [1, 4]) == " great ,  great !"  # "A", "film", "truly", "acting" gone


def test_resolve_k() -> None:
    """Return nothing; 20% rounds up over all words, and k is capped at the scored words."""
    assert faithfulness.resolve_k("20%", 11, 11) == 3
    assert faithfulness.resolve_k("10", 30, 7) == 7
    assert faithfulness.resolve_k("1", 30, 30) == 1


def _entry(predict_proba, text: str, scores: list[float | None]) -> dict:
    """Return a fake E6 entry for text, with the model's real prediction."""
    proba = predict_proba([text])[0]
    return {"id": 1, "version": "original", "tokens": overlap.words(text), "scores": scores,
            "predicted": int(proba.argmax()), "proba": float(proba.max())}


@pytest.mark.parametrize("text", DOCUMENTS[:3])
def test_linear_measures_match_a_recomputation(models_dir: Path, text: str) -> None:  # noqa: F811
    """Return nothing; both measures equal direct predict_proba differences on the edited texts."""
    predict_proba, _ = occlusion.load_predictor("linear_bigram", models_dir)
    scores = [float(i % 3) for i in range(len(overlap.words(text)))]
    entry = _entry(predict_proba, text, scores)
    rows, gap = faithfulness.document_rows(predict_proba, text, entry, "linear_bigram", "contribution")
    pipeline = joblib.load(models_dir / "linear_bigram.joblib")
    y, full = entry["predicted"], entry["proba"]
    assert gap == 0.0 and [r["k_label"] for r in rows] == list(faithfulness.K_LABELS)
    for row in rows:
        top = overlap.top_k(scores, row["k"])
        removed = pipeline.predict_proba([faithfulness.remove_words(text, top)])[0][y]
        kept = pipeline.predict_proba([faithfulness.keep_words(text, top)])[0][y]
        assert row["comprehensiveness"] == pytest.approx(full - removed, abs=1e-12)
        assert row["sufficiency"] == pytest.approx(full - kept, abs=1e-12)


def test_same_code_runs_on_distilbert(tiny_dir: Path) -> None:
    """Return nothing; the deep model goes through the same helper and gives finite values."""
    predict_proba, _ = occlusion.load_predictor(tiny_dir.name, tiny_dir.parent)
    text = "a good film, a dull plot"
    entry = _entry(predict_proba, text, [0.1, 0.5, 0.2, 0.0, -0.3, 0.4])
    rows, gap = faithfulness.document_rows(predict_proba, text, entry, "distilbert", "integrated_gradients")
    assert gap <= faithfulness.PROBA_TOLERANCE
    assert all(np.isfinite([r["comprehensiveness"], r["sufficiency"]]).all() for r in rows)


def test_unscored_words_are_never_chosen(models_dir: Path) -> None:  # noqa: F811
    """Return nothing; k is capped at the scored words and random draws skip None."""
    predict_proba, _ = occlusion.load_predictor("linear_bigram", models_dir)
    text = "great film but a dull plot"
    entry = _entry(predict_proba, text, [0.9, 0.1, None, None, None, None])
    rows, _ = faithfulness.document_rows(predict_proba, text, entry, "m", "contribution")
    assert [r["k"] for r in rows] == [1, 2, 2, 2]
    random_rows = faithfulness.random_rows(predict_proba, text, entry, "m", random.Random(0), 5)
    assert [r["k"] for r in random_rows] == [1, 2, 2, 2]


def test_random_baseline_is_repeatable(models_dir: Path) -> None:  # noqa: F811
    """Return nothing; the same seed gives the same means."""
    predict_proba, _ = occlusion.load_predictor("linear_bigram", models_dir)
    text = DOCUMENTS[2]
    entry = _entry(predict_proba, text, [0.0] * len(overlap.words(text)))
    first = faithfulness.random_rows(predict_proba, text, entry, "m", random.Random(13), 10)
    assert first == faithfulness.random_rows(predict_proba, text, entry, "m", random.Random(13), 10)


def test_a_different_model_fails_loudly(models_dir: Path) -> None:  # noqa: F811
    """Return nothing; a stored probability the model does not reproduce stops the run."""
    predict_proba, _ = occlusion.load_predictor("linear_bigram", models_dir)
    text = DOCUMENTS[0]
    entry = {**_entry(predict_proba, text, [0.0] * 6), "proba": 0.123}
    with pytest.raises(ValueError, match="differs from the E6 file"):
        faithfulness.document_rows(predict_proba, text, entry, "m", "contribution")


def test_table_and_figures_end_to_end(models_dir: Path, tmp_path: Path) -> None:  # noqa: F811
    """Return nothing; six sources x four k per document, and both figures are written."""
    predict_proba, _ = occlusion.load_predictor("linear_bigram", models_dir)
    documents = [{"id": i, "original": t} for i, t in enumerate(DOCUMENTS[:2])]
    for _, _, name in overlap.SOURCES:
        entries = [{**_entry(predict_proba, d["original"], [1.0] * len(overlap.words(d["original"]))), "id": d["id"]}
                   for d in documents]
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps({"documents": entries}), encoding="utf-8")
    predictors = {"linear_bigram": predict_proba, "distilbert": predict_proba}
    table, gap = faithfulness.faithfulness_table(documents, predictors, 3, tmp_path)
    assert list(table.columns) == faithfulness.COLUMNS and len(table) == 2 * 6 * 4 and gap == 0.0
    for measure in faithfulness.MEASURES:
        assert faithfulness.curve_figure(table, measure, tmp_path / f"{measure}.png").stat().st_size > 0
