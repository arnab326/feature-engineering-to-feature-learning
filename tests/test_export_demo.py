"""Tests for src/export_demo.py on a small fake results/ folder; nothing is downloaded and git is not called."""

import json
import subprocess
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
SUMMARY = {
    "seed": 13,
    "counts": {"train": {"original": {"negative": 4, "positive": 6}},
               "test": {v: {"negative": 2, "positive": 6} for v in ("original", "revised")}},
    "ag_news": {"source": "x"},
}


def _build(results: Path, **kwargs) -> dict:
    """Return the files built from the fake results, without reading the real concept names."""
    kwargs.setdefault("concept_names", results / "no_names.json")
    return export_demo.build_files(results, "abc123", "2026-12-15T00:00:00+05:30", **kwargs)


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
    (root / "dataset_summary.json").write_text(json.dumps(SUMMARY))
    by_seed = [[m, "test", v, seed, metric, value] for m in ("linear_bigram", "linear_unigram") for v in ("original", "revised")
               for seed in (21, 13) for metric, value in (("accuracy_ci95_low", 0.7), ("accuracy_ci95_high", 0.9))]
    pd.DataFrame(by_seed, columns=["model", "split", "version", "seed", "metric", "value"]).to_csv(root / "metrics.csv", index=False)
    run = {"experiment": "E3", "model": "distilbert", "seed": 13}
    (root / "train_linear_run_log.json").write_text(json.dumps(
        {"unigram": {**run, "experiment": "E1"}, "bigram": {**run, "experiment": "E2"}}))
    (root / "train_transformer_run_log.json").write_text(json.dumps({**run, "device": "cuda", "base_model": "b"}))
    (root / "train_transformer_run_log_ag_news.json").write_text(json.dumps({**run, "experiment": "F3"}))
    ag = [["F3", "distilbert", "test", "original", 13, m, v, b] for m, v, b in
          (("n", 8, None), ("accuracy", 0.9, 0.25), ("macro_f1", 0.8, 0.1),
           ("accuracy_ci95_low", 0.85, None), ("accuracy_ci95_high", 0.95, None))]
    pd.DataFrame(ag, columns=["experiment", "model", "split", "version", "seed", "metric", "value", "baseline"]
                 ).to_csv(root / "metrics_ag_news.csv", index=False)
    compared = {k: 1 for k in ("headline", "entries_used", "min_documents", "ks", "chance", "validity_check", "methods")}
    selected = {k: 2 for k in ("statistic", "ranking", "n_documents", "vocabulary_size", "top_per_class", "terms")}
    for dataset in ("sentiment", "ag_news"):
        (root / f"rq4_overlap_{dataset}.json").write_text(json.dumps(compared))
        (root / f"chi2_selected_{dataset}.json").write_text(json.dumps(selected))
    pd.DataFrame([["pretrained", 0, "length", 0.9, 0.3, 0.4, 0.5]],
                 columns=["variant", "layer", "property", "accuracy", "majority", "control_accuracy", "selectivity"]
                 ).to_csv(root / "probing.csv", index=False)
    log = {k: "x" for k in ("documents", "probe_split", "variants", "hidden_states", "properties", "thirds",
                            "probe", "baselines", "device")}
    (root / "probing_run_log.json").write_text(json.dumps(log))
    runs = [{"name": name, "main": name == "classifsae_lambda1", "settings": {}, "racc": {}, "summary": {},
             "full_reconstruction_agreement": 0.9, "concept_ids": [0], "concepts": [{"id": 0, "n_active": 3}]}
            for name in (*export_demo.CARD_RUNS, "classifsae_lambda10")]
    setup = {k: "x" for k in ("dataset", "split", "seed", "n_documents", "encoder", "top_words",
                              "min_word_documents", "activation_rule", "concept_sim_source")}
    (root / "concepts.json").write_text(json.dumps({**setup, "saes": runs}))
    return root


def test_every_file_is_built_with_a_status(results: Path) -> None:
    """Return nothing; all eight files are present, only the audit is not measured, and meta says so."""
    files = _build(results)
    assert set(files) == {"meta", *export_demo.FILES}
    assert {n: f["status"] for n, f in files.items() if f["status"] != "measured"} == {"audit": "not_measured"}
    meta = files["meta"]
    assert meta["git_commit"] == "abc123" and meta["files"]["audit"] == "not_measured"
    assert meta["datasets"]["ag_news"] == {"source": "x"} and "ag_news" not in meta["datasets"]["sentiment"]
    assert meta["labels"]["ag_news"]["1"] == "sports"
    explanations = files["explanations"]
    assert explanations["edit_overlap"][0] == {"model": "linear_bigram", "method": "contribution", "k": 5,
                                               "overlap": 0.5, "chance": 0.1, "n_documents": 2}
    assert [r["k_label"] for r in explanations["faithfulness"]] == list(export_demo.K_LABELS)
    assert files["examples"]["invented_word"]["models"]["linear_bigram"]["predicted"] == "negative"


def test_every_accuracy_row_carries_its_baseline(results: Path) -> None:
    """Return nothing; the sentiment baseline is the commonest train class scored on test."""
    accuracy = _build(results)["accuracy"]
    rows = accuracy["sentiment"]
    assert len(rows) == 8 and any(r["std_sample"] is None for r in rows)  # a single seed has no std
    by_metric = {r["metric"]: r["baseline_majority_class"] for r in rows}
    assert by_metric["accuracy"] == pytest.approx(0.75)  # train majority is positive: 6 of 8 test
    assert by_metric["macro_f1"] == pytest.approx((2 * 0.75 / 1.75) / 2)
    first, second = accuracy["ag_news"]
    assert (first["baseline_majority_class"], first["ci95_low"], first["n_documents"]) == (0.25, 0.85, 8)
    assert (second["baseline_majority_class"], second["ci95_low"]) == (0.1, None)


def test_intervals_per_seed_and_training_runs(results: Path) -> None:
    """Return nothing; accuracy rows carry each seed's interval in order, and a device a log lacks is null."""
    files = _build(results, log_dates={"train_log": "2026-12-14T00:00:00+05:30"})
    by_metric = {r["metric"]: r for r in files["accuracy"]["sentiment"] if r["model"] == "linear_bigram"}
    assert [i["seed"] for i in by_metric["accuracy"]["seed_intervals"]] == [13, 21]
    assert by_metric["accuracy"]["seed_intervals"][0]["ci95_high"] == 0.9
    assert by_metric["macro_f1"]["seed_intervals"] == []
    runs = {r["experiment"]: r for r in files["meta"]["runs"]}
    assert list(runs) == ["E1", "E2", "E3", "F3"] and runs["E2"]["device"] is None
    assert (runs["E3"]["device"], runs["E3"]["log_committed_at"]) == ("cuda", "2026-12-14T00:00:00+05:30")
    assert runs["F3"]["log"] == "results/train_transformer_run_log_ag_news.json" and runs["F3"]["log_committed_at"] is None


def test_concept_cards_only_for_card_runs_and_names_by_hand(results: Path, tmp_path: Path) -> None:
    """Return nothing; other runs have no cards, names are null unless written, and unknown ids raise."""
    saes = {r["name"]: r for r in _build(results)["concepts"]["saes"]}
    assert saes["classifsae_lambda10"]["concepts"] is None
    assert saes["topk"]["concepts"][0]["name"] is None
    names = tmp_path / "names.json"
    names.write_text(json.dumps({"topk": {"0": "sport"}}))
    saes = {r["name"]: r for r in _build(results, concept_names=names)["concepts"]["saes"]}
    assert saes["topk"]["concepts"][0]["name"] == "sport"
    assert saes["classifsae_lambda1"]["concepts"][0]["name"] is None
    for bad in ({"topk": {"9": "x"}}, {"classifsae_lambda10": {"0": "x"}}):
        names.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="not exported"):
            _build(results, concept_names=names)


def test_an_audit_that_ran_is_passed_through(results: Path) -> None:
    """Return nothing; a results/audit.json turns the audit into a measured file."""
    (results / "audit.json").write_text(json.dumps({"share_changed": 0.0}))
    assert _build(results)["audit"] == {"status": "measured", "results": {"share_changed": 0.0}}


def test_examples_are_balanced_repeatable_and_carry_edit_spans(results: Path) -> None:
    """Return nothing; three ids per label, the same each time, with E7's edit spans and nulls kept."""
    first = _build(results)["examples"]["examples"]
    labels = [PAIRS[e["id"]][0] for e in first]
    assert len(first) == 6 and labels == [0, 0, 0, 1, 1, 1]
    assert [e["id"] for e in first] == [e["id"] for e in _build(results)["examples"]["examples"]]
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
        _build(results)


def test_words_that_differ_from_the_text_fail(results: Path) -> None:
    """Return nothing; an explanation file out of step with the documents raises."""
    path = results / "explanations" / "e6_linear_bigram.json"
    content = json.loads(path.read_text())
    for entry in content["documents"]:
        entry["tokens"] = ["x"]
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="words differ"):
        _build(results)


def test_output_is_byte_identical_and_has_no_nan(results: Path, tmp_path: Path) -> None:
    """Return nothing; two writes match byte for byte, and NaN stops every write."""
    first = export_demo.write_files(_build(results), tmp_path / "a")
    second = export_demo.write_files(_build(results), tmp_path / "b")
    assert [p.name for p in first] == [p.name for p in second]
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
    with pytest.raises(ValueError):
        export_demo.write_files({"good": {}, "bad": {"x": float("nan")}}, tmp_path / "nan")
    assert not (tmp_path / "nan").exists()


def test_uncommitted_changes_stop_the_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; changed paths other than the ignored outputs block main()."""
    porcelain = " M results/overlap.csv\n?? web/public/data/meta.json"
    monkeypatch.setattr(export_demo, "_git", lambda *args: porcelain)
    assert export_demo.uncommitted_changes(("web/public/data/meta.json",)) == ["results/overlap.csv"]
    monkeypatch.setattr("sys.argv", ["export_demo"])
    with pytest.raises(RuntimeError, match="results/overlap.csv"):
        export_demo.main()


def test_the_first_status_line_keeps_its_leading_space(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; a modified output listed first is still recognised and ignored."""
    completed = subprocess.CompletedProcess([], 0, stdout=" M web/public/data/meta.json\n")
    monkeypatch.setattr(export_demo.subprocess, "run", lambda *args, **kwargs: completed)
    assert export_demo.uncommitted_changes(("web/public/data/meta.json",)) == []
