"""Tests for src/error_analysis.py with hand-made predictions, a fitted pipeline and a tiny DistilBERT; nothing is downloaded."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from src import config, error_analysis
from tests.test_occlusion import models_dir  # noqa: F401  (fixture: a fitted linear_bigram.joblib)

# id: (label, linear_bigram prediction, distilbert prediction)
HAND = {1: (0, 0, 0), 2: (1, 1, 0), 3: (1, 0, 1), 4: (0, 1, 1), 5: (0, 1, 0), 6: (1, 1, 1)}


def _predictions(hand: dict = HAND) -> pd.DataFrame:
    """Return a predictions table built from HAND, with fixed confidences."""
    rows = [
        {"id": i, "label": values[0], "model": model, "predicted": values[column], "confidence": 0.75}
        for model, column in (("linear_bigram", 1), ("distilbert", 2))
        for i, values in hand.items()
    ]
    return pd.DataFrame(rows, columns=error_analysis.PREDICTION_COLUMNS)


def test_cells_on_hand_made_predictions() -> None:
    """Return nothing; ids 1 and 6 both right, 2 only E2, 3 and 5 only DistilBERT, 4 both wrong."""
    counts = dict(zip(*error_analysis.cells(_predictions())[["cell", "count"]].T.values))
    assert counts == {"both_correct": 2, "only_linear_bigram_correct": 1, "only_distilbert_correct": 2, "both_wrong": 1}


def _metrics(path: Path, predictions: pd.DataFrame, change: int = 0) -> Path:
    """Return a fake metrics.csv matching predictions, with the both_wrong count shifted by change."""
    rows = []
    for model in error_analysis.MODELS:
        part = predictions[predictions["model"] == model]
        for t, tn in config.LABELS.items():
            for p, pn in config.LABELS.items():
                count = int(((part["label"] == t) & (part["predicted"] == p)).sum())
                rows.append([model, f"confusion_true_{tn}_predicted_{pn}", count])
    for cell in error_analysis.cells(predictions).itertuples():
        rows.append(["distilbert|linear_bigram", error_analysis.MCNEMAR_KEYS[cell.cell], cell.count + (change if cell.cell == "both_wrong" else 0)])
    table = pd.DataFrame(rows, columns=["model", "metric", "value"]).assign(split="test", version="original", seed=config.SEED)
    table.to_csv(path, index=False)
    return path


def test_check_against_metrics(tmp_path: Path) -> None:
    """Return nothing; matching counts pass, a changed cell count raises."""
    predictions = _predictions()
    error_analysis.check_against_metrics(predictions, _metrics(tmp_path / "ok.csv", predictions))
    with pytest.raises(ValueError, match="both_wrong"):
        error_analysis.check_against_metrics(predictions, _metrics(tmp_path / "bad.csv", predictions, change=1))


def test_sample_cell() -> None:
    """Return nothing; a small cell is taken whole, a large one gives 10 sorted ids, the same each time."""
    assert error_analysis.sample_cell([5, 3, 9]) == [3, 5, 9]
    ids = list(range(100, 153))
    chosen = error_analysis.sample_cell(ids)
    assert len(chosen) == 10 and chosen == sorted(chosen) and set(chosen) <= set(ids)
    assert chosen == error_analysis.sample_cell(list(reversed(ids)))


def test_markdown_escapes_and_leaves_cause_empty() -> None:
    """Return nothing; pipes are escaped, line breaks collapsed, and no cause is filled in."""
    texts = {i: f"review {i} | with a pipe\nand a break" for i in HAND}
    content = error_analysis.samples_markdown(_predictions(), texts)
    assert "review 3 \\| with a pipe and a break" in content
    assert "## only_distilbert_correct (2 of 2)" in content and "## only_linear_bigram_correct (1 of 1)" in content
    assert "review 1 " not in content and "review 4 " not in content  # agreement cells are not sampled
    assert error_analysis.filled_causes(content) == []


def test_write_refuses_to_overwrite_filled_causes(tmp_path: Path) -> None:
    """Return nothing; an empty-cause file is overwritten, a filled one is not."""
    content = error_analysis.samples_markdown(_predictions(), {i: "text" for i in HAND})
    path = error_analysis.write_samples(content, tmp_path / "samples.md")
    error_analysis.write_samples(content, path)  # all causes empty: fine
    filled = content.replace("| text |  |", "| text | sarcasm |", 1)
    path.write_text(filled, encoding="utf-8")
    assert error_analysis.filled_causes(filled) == ["3"]
    with pytest.raises(FileExistsError, match="3"):
        error_analysis.write_samples(content, path)
    assert path.read_text(encoding="utf-8") == filled


def test_predict_with_both_model_kinds(models_dir: Path, tiny_dir: Path) -> None:  # noqa: F811
    """Return nothing; one row per model and review, confidence is the predicted class's probability."""
    shutil.copytree(tiny_dir, models_dir / "distilbert")
    texts, labels, ids = ["a good film", "a dull plot", "great"], [1, 0, 1], [7, 8, 9]
    table = error_analysis.predict(texts, labels, ids, models_dir)
    assert list(table.columns) == error_analysis.PREDICTION_COLUMNS and len(table) == 6
    assert list(table["model"]) == ["linear_bigram"] * 3 + ["distilbert"] * 3
    assert table["confidence"].between(0.5, 1.0).all() and set(table["predicted"]) <= set(config.LABELS)
