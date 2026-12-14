"""Tests for --sample, --device and --dataset on the three explainers; nothing is downloaded."""

import json
import shutil
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config, data, explain_linear, explain_transformer, occlusion

TEXTS = ["a good film", "a bad plot", "great film !", "dull bad plot", "good good plot", "a dull film"]
LABELS = [1, 0, 1, 0, 1, 0]
IDS = [50, 40, 30, 20, 10, 60]


@pytest.fixture
def project(tiny_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a throwaway project root with both sentiment models and six fake test documents."""
    models = tmp_path / "models"
    shutil.copytree(tiny_dir, models / "distilbert")
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(random_state=config.SEED))])
    joblib.dump(pipeline.fit(TEXTS, LABELS), models / "linear_bigram.joblib")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MODELS_DIR", models)
    entry = config.DATASETS["sentiment"]
    monkeypatch.setitem(config.DATASETS, "sentiment", config.DatasetConfig(entry.labels, entry.data_dir, models))
    monkeypatch.setattr(data, "load_dataset_split", lambda *a, **k: (TEXTS, LABELS, IDS))
    return tmp_path


def test_sample_is_seeded_and_bounded(project: Path) -> None:
    """Return nothing; the same ids come back every time, sorted, and a bad N is refused."""
    first = explain_linear.sample_documents(4)
    assert first == explain_linear.sample_documents(4)
    assert [d["id"] for d in first] == sorted(d["id"] for d in first)
    for n in (0, 7):
        with pytest.raises(ValueError):
            explain_linear.sample_documents(n)


@pytest.mark.parametrize(("module", "outputs", "log"), [
    (explain_linear, ["sample3_linear_bigram.json"], "explain_linear_sample3_run_log.json"),
    (explain_transformer, ["sample3_ig_distilbert_pad_steps50.json"], "explain_transformer_sample3_run_log.json"),
    (occlusion, ["sample3_occlusion_linear_bigram.json", "sample3_occlusion_distilbert.json"], "occlusion_sample3_run_log.json"),
])
def test_sample_flag_writes_its_own_files(project: Path, monkeypatch, module, outputs, log) -> None:
    """Return nothing; --sample writes sample<N>_* files and a run log that no other run uses."""
    monkeypatch.setattr("sys.argv", ["prog", "--sample", "3", "--device", "cpu"])
    module.main()
    ids = [d["id"] for d in explain_linear.sample_documents(3)]
    for name in outputs:
        content = json.loads((project / "results" / "explanations" / name).read_text(encoding="utf-8"))
        assert content["ids"] == ids
        assert {e["version"] for e in content["documents"]} == {"original"}
    assert (project / "results" / log).is_file()


def test_sample_and_e6_cannot_be_combined(monkeypatch) -> None:
    """Return nothing; the two document sets are alternatives."""
    for module in (explain_linear, explain_transformer, occlusion):
        monkeypatch.setattr("sys.argv", ["prog", "--e6", "--sample", "3"])
        with pytest.raises(SystemExit):
            module.main()


def test_missing_gpu_is_refused(monkeypatch) -> None:
    """Return nothing; asking for cuda without one fails instead of falling back to the CPU."""
    monkeypatch.setattr(explain_transformer.torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with pytest.raises(ValueError):
        explain_transformer.check_device("cuda")


def test_occlusion_handles_four_classes() -> None:
    """Return nothing; occlusion works for any number of classes, also when no word is readable."""
    import numpy as np

    def proba(texts):
        return np.array([[0.1, 0.2, 0.3, 0.4] for _ in texts])

    assert occlusion.explain_document(proba, "stocks fell")["predicted"] == 3
    assert occlusion.explain_document(proba, "stocks fell", read_until=0)["scores"] == [None, None]
