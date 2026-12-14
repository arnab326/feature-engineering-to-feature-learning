"""Tests for src/train_transformer.py with a tiny random DistilBERT; nothing is downloaded."""

import json
from pathlib import Path

import pytest
import torch

from src import config, evaluate, train_transformer

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "very", "good", "bad", "film", "dull", "plot", "lively"]
MAX_LENGTH = 12


@pytest.fixture
def tiny_model(tmp_path: Path) -> str:
    """Return the path of a tiny random DistilBERT and tokenizer saved to disk."""
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizer

    directory = tmp_path / "tiny"
    DistilBertTokenizer(vocab={w: i for i, w in enumerate(WORDS)}, model_max_length=16).save_pretrained(directory)
    settings = DistilBertConfig(
        vocab_size=len(WORDS), dim=8, n_layers=1, n_heads=2, hidden_dim=16, max_position_embeddings=16
    )
    torch.manual_seed(0)
    DistilBertForSequenceClassification(settings).save_pretrained(directory)
    return str(directory)


def _train(repo: Path, model: str, out: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Return the report of a short run into a temporary directory."""
    monkeypatch.setattr(train_transformer, "MIN_VALIDATION_ACCURACY", -1.0)  # a random tiny model may score 0
    return train_transformer.train(model, MAX_LENGTH, 2, repo, out / "models", out / "results")


def test_max_length_is_read_from_the_summary(tmp_path: Path) -> None:
    """Return nothing; the smallest measured length under the truncation limit is chosen."""
    path = tmp_path / "summary.json"
    measured = {"256": 26.2, "384": 3.3, "512": 0.0}
    path.write_text(json.dumps({"lengths": {"train": {"original": {"truncated_percent": measured}}}}))
    assert train_transformer.read_max_length(path) == (384, 3.3)
    path.write_text(json.dumps({"lengths": {"train": {"original": {"truncated_percent": {"256": 26.2}}}}}))
    with pytest.raises(ValueError):
        train_transformer.read_max_length(path)


def test_real_summary_gives_a_supported_length() -> None:
    """Return nothing; the committed summary yields a length DistilBERT can take."""
    length, percent = train_transformer.read_max_length()
    assert length <= 512 and percent < train_transformer.MAX_TRUNCATED_PERCENT


def test_ties_keep_the_earlier_epoch() -> None:
    """Return nothing; only a strictly higher score counts as an improvement."""
    assert train_transformer.is_improvement(None, 0.0)
    assert train_transformer.is_improvement(0.5, 0.6)
    assert not train_transformer.is_improvement(0.5, 0.5)


def test_saved_model_carries_seed_labels_and_length(
    repo: Path, tiny_model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return nothing; evaluate.py finds the model and reads its seed and max_length."""
    report = _train(repo, tiny_model, tmp_path, monkeypatch)
    directory = tmp_path / "models" / "distilbert"
    saved = json.loads((directory / "config.json").read_text())
    assert saved["seed"] == config.SEED
    assert {int(k): v for k, v in saved["id2label"].items()} == config.LABELS
    assert json.loads((directory / "tokenizer_config.json").read_text())["model_max_length"] == MAX_LENGTH
    assert evaluate.find_models(tmp_path / "models") == [directory]
    assert evaluate.load_predictor(directory)[1] == config.SEED
    log = json.loads((tmp_path / "results" / "train_transformer_run_log.json").read_text())
    for key in ("seed", "max_length", "learning_rate", "batch_size", "device", "runtime_seconds", "best_epoch"):
        assert key in log
    assert report["config"]["best_epoch"] <= report["config"]["epochs_run"] <= 2


def test_same_seed_gives_identical_weights(
    repo: Path, tiny_model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return nothing; two CPU runs differ in runtime at most."""
    from transformers import AutoModelForSequenceClassification

    first = _train(repo, tiny_model, tmp_path / "a", monkeypatch)
    second = _train(repo, tiny_model, tmp_path / "b", monkeypatch)
    del first["runtime_seconds"], second["runtime_seconds"]
    assert first == second
    a = AutoModelForSequenceClassification.from_pretrained(tmp_path / "a" / "models" / "distilbert").state_dict()
    b = AutoModelForSequenceClassification.from_pretrained(tmp_path / "b" / "models" / "distilbert").state_dict()
    assert all(torch.equal(a[name], b[name]) for name in a)


def test_other_seed_gets_its_own_name(
    repo: Path, tiny_model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return nothing; seed 21 writes distilbert_seed21 with that seed, and differs from seed 13."""
    monkeypatch.setattr(train_transformer, "MIN_VALIDATION_ACCURACY", -1.0)
    report = train_transformer.train(tiny_model, MAX_LENGTH, 1, repo, tmp_path / "models", tmp_path / "results", seed=21)
    directory = tmp_path / "models" / "distilbert_seed21"
    assert report["config"]["model"] == "distilbert_seed21" and report["config"]["seed"] == 21
    assert json.loads((directory / "config.json").read_text())["seed"] == 21
    for name in ("metrics_distilbert_seed21.json", "train_transformer_run_log_seed21.json"):
        assert (tmp_path / "results" / name).exists()
    assert not (tmp_path / "models" / "distilbert").exists()
    from transformers import AutoModelForSequenceClassification

    train_transformer.train(tiny_model, MAX_LENGTH, 1, repo, tmp_path / "models", tmp_path / "results")
    a = AutoModelForSequenceClassification.from_pretrained(directory).state_dict()
    b = AutoModelForSequenceClassification.from_pretrained(tmp_path / "models" / "distilbert").state_dict()
    assert not all(torch.equal(a[k], b[k]) for k in a)


def _fake_ag_news(split: str, data_dir: Path | None = None) -> tuple[list[str], list[int], list[int]]:
    """Return eight miniature four-class documents."""
    texts = [f"{a} {b} film" for a in ("good", "bad") for b in ("plot", "dull", "lively", "very")]
    return texts, [0, 1, 2, 3, 0, 0, 2, 3], list(range(len(texts)))


@pytest.fixture
def ag_news(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; replace the AG News loader with the miniature one."""
    from src import data

    monkeypatch.setattr(data, "load_ag_news", _fake_ag_news)


@pytest.fixture
def headless_model(tiny_model: str, tmp_path: Path) -> str:
    """Return the tiny model without its two-class head, like the real base model."""
    from transformers import AutoModel, AutoTokenizer

    directory = tmp_path / "headless"
    AutoModel.from_pretrained(tiny_model).save_pretrained(directory)
    AutoTokenizer.from_pretrained(tiny_model).save_pretrained(directory)
    return str(directory)


def test_ag_news_length_follows_the_same_rule() -> None:
    """Return nothing; the rule reads the ag_news part of the committed summary."""
    length, percent = train_transformer.read_max_length(dataset="ag_news")
    assert length == 256 and percent < train_transformer.MAX_TRUNCATED_PERCENT


def test_ag_news_model_has_four_labels_and_its_own_files(headless_model: str, tmp_path: Path, ag_news: None) -> None:
    """Return nothing; file names carry the dataset, the model four classes, the report a baseline."""
    out = tmp_path / "results"
    report = train_transformer.train(
        headless_model, MAX_LENGTH, 1, models_dir=tmp_path / "models", results_dir=out, dataset="ag_news", limit=8
    )
    saved = json.loads((tmp_path / "models" / "distilbert" / "config.json").read_text())
    assert {int(k): v for k, v in saved["id2label"].items()} == config.DATASETS["ag_news"].labels
    assert report["config"]["experiment"] == "F3" and report["config"]["dataset"] == "ag_news"
    assert report["majority_baseline"]["majority_class"] == 0
    assert len(report["validation"]["confusion_matrix"]) == 4
    assert (out / "metrics_ag_news_distilbert.json").exists()
    assert (out / "train_transformer_run_log_ag_news.json").exists()
    assert not (out / "metrics_distilbert.json").exists()


def test_limit_writes_only_under_the_smoke_directory(
    headless_model: str, tmp_path: Path, ag_news: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return nothing; a smoke run leaves the real model and result locations alone."""
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    report = train_transformer.train(headless_model, MAX_LENGTH, 1, dataset="ag_news", limit=4)
    smoke = tmp_path / "models" / "smoke" / "ag_news"
    assert report["config"]["limit"] == 4 and report["config"]["split_sizes"] == {"train": 4, "validation": 4}
    assert (smoke / "distilbert" / "config.json").exists()
    assert (smoke / "results" / "metrics_ag_news_distilbert.json").exists()
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == ["smoke"]
    with pytest.raises(ValueError):
        train_transformer.train(headless_model, MAX_LENGTH, 1, dataset="ag_news", limit=0)

    csv = evaluate.evaluate_all(splits=("dev",), dataset="ag_news", limit=4)
    assert csv == smoke / "results" / "metrics_ag_news.csv"
