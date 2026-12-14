"""Tests for src/export_demo.py on a small fake results/ folder; nothing is downloaded and git is not called."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import export_demo
from src.overlap import edit_spans, words

PAIRS = {  # id: (label, original, revised)
    1: (0, "A dull, slow film.", "A lively, quick film."),
    2: (0, "Boring plot and bad acting.", "Gripping plot and good acting."),
    3: (0, "I hated every minute.", "I loved every minute."),
    4: (0, "Not worth it at all.", "Worth it after all."),
    5: (1, "A great film, truly great.", "A poor film, truly poor."),
    6: (1, "Wonderful and moving.", "Tedious and flat."),
    7: (1, "The best film this year.", "The worst film this year."),
    8: (1, "I loved the ending.", "I hated the ending."),
}


def _entry(doc_id: int, version: str, text: str, model: str) -> dict:
    """Return a fake E6 explanation entry whose scores are the word positions."""
    tokens = words(text)
    scores = [float(i) for i in range(len(tokens))]
    if model == "distilbert":
        scores[-1] = None  # an unread word must stay null
    return {"id": doc_id, "version": version, "label": 0, "tokens": tokens, "scores": scores,
            "predicted": 1, "proba": 0.75, "meta": {}}


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Return a fake results/ folder holding every source the export reads."""
    root = tmp_path / "results"
    (root / "explanations").mkdir(parents=True)
    documents = [{"id": i, "label": l, "label_name": "x", "revised_label": 1 - l, "original": o, "revised": r}
                 for i, (l, o, r) in PAIRS.items()]
    (root / "e6_documents.json").write_text(json.dumps({"seed": 13, "ids": list(PAIRS), "documents": documents}))
    for model, name in (("linear_bigram", "e6_linear_bigram.json"), ("distilbert", "e6_ig_distilbert_pad_steps50.json")):
        entries = [_entry(d["id"], v, d[v], model) for d in documents for v in ("original", "revised")]
        (root / "explanations" / name).write_text(json.dumps({"documents": entries}))
    metrics = [[e, m, "test", v, metric, n, s, 0.8, std] for e, m, n, s, std in
               (("E2", "linear_bigram", 3, "13 21 42", 0.0), ("E1", "linear_unigram", 1, "13", float("nan")))
               for v in ("original", "revised") for metric in ("accuracy", "macro_f1", "recall_positive")]
    pd.DataFrame(metrics, columns=["experiment", "model", "split", "version", "metric", "n_seeds", "seeds", "mean", "std_sample"]
                 ).to_csv(root / "metrics_summary.csv", index=False)
    pd.DataFrame([[i, "linear_bigram", "contribution", k, 0.5, 0.1, 10, 2] for i in (1, 2) for k in (5, 10)],
                 columns=["doc_id", "model", "method", "k", "overlap", "chance", "n_words", "n_spans"]).to_csv(root / "overlap.csv", index=False)
    pd.DataFrame([[i, "distilbert", "random", k, 1, 0.2, 0.3] for i in (1, 2) for k in export_demo.K_LABELS],
                 columns=["doc_id", "model", "method", "k_label", "k", "comprehensiveness", "sufficiency"]).to_csv(root / "faithfulness.csv", index=False)
    invented = {"text": "a snorfled film", "word": "snorfled", "word_positions": [1], "tfidf_features_containing_word": [],
                "distilbert_subwords": ["s", "##nor"],
                "explanations": {m: {**_entry(0, "original", "a snorfled film", m), "predicted": 0} for m in export_demo.METHODS}}
    (root / "explanations" / "invented_word.json").write_text(json.dumps(invented))
    (root / "dataset_summary.json").write_text(json.dumps({"seed": 13, "counts": {"test": 488}}))
    return root


def test_demo_has_every_section(results: Path) -> None:
    """Return nothing; all top-level keys are present and taken from the fake results."""
    demo = export_demo.build_demo(results, "abc123", "2026-12-15T00:00:00+05:30")
    assert list(demo) == ["source", "generated_at", "git_commit", "labels", "metrics_summary", "overlap",
                          "faithfulness", "examples", "invented_word", "dataset_summary"]
    assert demo["git_commit"] == "abc123" and demo["dataset_summary"] == {"seed": 13, "counts": {"test": 488}}
    assert {r["metric"] for r in demo["metrics_summary"]} == {"accuracy", "macro_f1"} and len(demo["metrics_summary"]) == 8
    assert any(r["std_sample"] is None for r in demo["metrics_summary"])  # a single seed has no std
    assert demo["overlap"][0] == {"model": "linear_bigram", "method": "contribution", "k": 5,
                                  "overlap": 0.5, "chance": 0.1, "n_documents": 2}
    assert [r["k_label"] for r in demo["faithfulness"]] == list(export_demo.K_LABELS)
    assert demo["invented_word"]["models"]["linear_bigram"]["predicted"] == "negative"


def test_examples_are_balanced_repeatable_and_carry_edit_spans(results: Path) -> None:
    """Return nothing; three ids per label, the same each time, with E7's edit spans and nulls kept."""
    first = export_demo.build_demo(results, "c", "t")["examples"]
    labels = [PAIRS[e["id"]][0] for e in first]
    assert len(first) == 6 and labels == [0, 0, 0, 1, 1, 1]
    assert [e["id"] for e in first] == [e["id"] for e in export_demo.build_demo(results, "c", "t")["examples"]]
    for example in first:
        _, original, revised = PAIRS[example["id"]]
        assert example["edit_spans"] == edit_spans(words(original), words(revised))
        assert example["original"]["text"] == original and example["revised"]["text"] == revised
        assert example["revised"]["label"] != example["original"]["label"]
        assert example["original"]["models"]["distilbert"]["scores"][-1] is None


@pytest.mark.parametrize("name", list(export_demo.SOURCES.values()))
def test_each_missing_source_fails_loudly(results: Path, name: str) -> None:
    """Return nothing; removing any one source raises and names it."""
    (results / name).unlink()
    with pytest.raises(FileNotFoundError, match=Path(name).name):
        export_demo.build_demo(results, "c", "t")


def test_words_that_differ_from_the_text_fail(results: Path) -> None:
    """Return nothing; an explanation file out of step with the documents raises."""
    path = results / "explanations" / "e6_linear_bigram.json"
    content = json.loads(path.read_text())
    for entry in content["documents"]:
        entry["tokens"] = ["x"]
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="words differ"):
        export_demo.build_demo(results, "c", "t")


def test_output_is_byte_identical_and_has_no_nan(results: Path, tmp_path: Path) -> None:
    """Return nothing; two writes match byte for byte, and NaN is refused rather than written."""
    first = export_demo.write_demo(export_demo.build_demo(results, "c", "t"), tmp_path / "a" / "demo.json")
    second = export_demo.write_demo(export_demo.build_demo(results, "c", "t"), tmp_path / "b" / "demo.json")
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(ValueError):
        export_demo.write_demo({"x": float("nan")}, tmp_path / "nan.json")


def test_uncommitted_changes_stop_the_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; changed paths other than the ignored outputs block main()."""
    porcelain = " M results/overlap.csv\n?? web/public/data/demo.json"
    monkeypatch.setattr(export_demo, "_git", lambda *args: porcelain)
    assert export_demo.uncommitted_changes(("web/public/data/demo.json",)) == ["results/overlap.csv"]
    monkeypatch.setattr("sys.argv", ["export_demo"])
    with pytest.raises(RuntimeError, match="results/overlap.csv"):
        export_demo.main()
