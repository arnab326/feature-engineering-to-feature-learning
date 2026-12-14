"""Tests for src/stability.py on hand-made score lists and small fake IG files; nothing is downloaded."""

import json
import math
from pathlib import Path

import pytest

from src import explain_transformer, stability


def test_spearman_identical_reversed_and_unscored() -> None:
    """Return nothing; same order gives 1, reversed gives -1, None is left out."""
    assert stability.spearman([0.1, 0.5, 0.3], [1.0, 9.0, 4.0]) == pytest.approx(1.0)
    assert stability.spearman([0.1, 0.5, 0.3], [0.3, -0.1, 0.0]) == pytest.approx(-1.0)
    assert stability.spearman([0.1, 0.5, None, 0.3], [1.0, 9.0, None, 4.0]) == pytest.approx(1.0)
    assert math.isnan(stability.spearman([0.2, 0.2, 0.2], [0.1, 0.5, 0.3]))


def test_jaccard_at_k() -> None:
    """Return nothing; two top-2 sets sharing one position give 1/3."""
    assert stability.jaccard_at_k([0.9, 0.8, 0.1, 0.0], [0.9, 0.1, 0.8, 0.0], k=2) == pytest.approx(1 / 3)
    assert stability.jaccard_at_k([0.9, 0.8, 0.1], [0.7, 0.6, 0.0], k=2) == 1.0


def _entry(doc_id: int, version: str, scores: list[float | None], delta: float, predicted: int = 1) -> dict:
    """Return a fake E6 IG entry."""
    meta = {"convergence_delta": delta, "logit_target": 2.0, "baseline_logit_target": 0.0}
    return {"id": doc_id, "version": version, "tokens": [f"w{i}" for i in range(len(scores))],
            "scores": scores, "predicted": predicted, "proba": 0.9, "meta": meta}


def _write(results_dir: Path, n_steps: int, entries: list[dict]) -> None:
    """Return nothing; write one fake IG file."""
    path = results_dir / stability.ig_file(n_steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"documents": entries}), encoding="utf-8")


def test_stability_table_end_to_end(tmp_path: Path) -> None:
    """Return nothing; one row per entry with the values worked out by hand."""
    _write(tmp_path, 50, [_entry(1, "original", [0.1, 0.5, 0.3, None], 0.2), _entry(1, "revised", [0.3, 0.2, 0.1], -0.1)])
    _write(tmp_path, 200, [_entry(1, "original", [0.2, 0.6, 0.4, None], 0.05), _entry(1, "revised", [0.1, 0.2, 0.3], 0.01)])
    table = stability.stability_table(tmp_path)
    assert list(table.columns) == stability.COLUMNS and len(table) == 2
    first, second = table.iloc[0], table.iloc[1]
    assert first["n_scored"] == 3 and first["spearman"] == pytest.approx(1.0) and first["jaccard_at_10"] == 1.0
    assert first["delta_ratio_50"] == pytest.approx(0.1) and first["delta_ratio_200"] == pytest.approx(0.025)
    assert second["spearman"] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "changed",
    [
        {"predicted": 0},
        {"tokens": ["x", "w1", "w2"]},
        {"scores": [0.1, None, 0.3]},
        {"version": "revised"},
    ],
)
def test_mismatched_runs_fail_loudly(tmp_path: Path, changed: dict) -> None:
    """Return nothing; any difference the step count cannot cause stops the run."""
    _write(tmp_path, 50, [_entry(1, "original", [0.1, 0.5, 0.3], 0.2)])
    _write(tmp_path, 200, [{**_entry(1, "original", [0.2, 0.6, 0.4], 0.05), **changed}])
    with pytest.raises(ValueError):
        stability.stability_table(tmp_path)


def test_ig_run_log_keeps_its_default_name() -> None:
    """Return nothing; n_steps 50 keeps the existing log names, other values get their own."""
    assert explain_transformer.run_log_name(True, 50) == "explain_transformer_e6_run_log.json"
    assert explain_transformer.run_log_name(False, 50) == "explain_transformer_run_log.json"
    assert explain_transformer.run_log_name(True, 200) == "explain_transformer_e6_steps200_run_log.json"
