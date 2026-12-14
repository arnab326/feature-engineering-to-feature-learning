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
