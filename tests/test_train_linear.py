"""Tests for src/train_linear.py on the miniature repository; nothing is downloaded."""

from pathlib import Path

import joblib
import pytest

from src import config, data, train_linear


def _train(repo: Path, out: Path, variant: str = "bigram") -> dict:
    """Return the report of one variant trained into a temporary directory."""
    return train_linear.train_variant(variant, repo, out / "models", out / "results")


def test_saved_pipeline_reproduces_predictions(repo: Path, tmp_path: Path) -> None:
    """Return nothing; a reloaded pipeline predicts as an identically fitted one does."""
    _train(repo, tmp_path)
    saved = joblib.load(tmp_path / "models" / "linear_bigram.joblib")
    train = data.load_split("train", "original", repo)
    dev = data.load_split("dev", "original", repo)
    fitted, _, _ = train_linear.select_c((1, 2), train, dev)
    assert saved.predict_proba(dev[0]).tolist() == fitted.predict_proba(dev[0]).tolist()


@pytest.mark.parametrize("variant", train_linear.VARIANTS)
def test_same_seed_gives_identical_metrics(repo: Path, tmp_path: Path, variant: str) -> None:
    """Return nothing; two runs differ in runtime at most."""
    first = _train(repo, tmp_path / "a", variant)
    second = _train(repo, tmp_path / "b", variant)
    del first["runtime_seconds"], second["runtime_seconds"]
    assert first == second


def test_vocabulary_comes_from_train_only(repo: Path, tmp_path: Path) -> None:
    """Return nothing; words found only in validation or test are not features."""
    _train(repo, tmp_path)
    pipeline = joblib.load(tmp_path / "models" / "linear_bigram.joblib")
    words = {word for term in pipeline.named_steps["tfidf"].vocabulary_ for word in term.split()}
    assert "train" in words and not words & {"dev", "test"}
    assert pipeline.named_steps["clf"].random_state == config.SEED


def test_training_never_loads_test(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; only the original train and dev parts are requested."""
    requested = []
    load_split = data.load_split

    def spy(split: str, version: str, repo_dir: Path) -> data.Split:
        requested.append((split, version))
        return load_split(split, version, repo_dir)

    monkeypatch.setattr(data, "load_split", spy)
    _train(repo, tmp_path)
    assert requested == [("train", "original"), ("dev", "original")]


def test_other_seed_gets_its_own_name(repo: Path, tmp_path: Path) -> None:
    """Return nothing; seed 21 writes linear_bigram_seed21 and stores that seed."""
    report = train_linear.train_variant("bigram", repo, tmp_path / "models", tmp_path / "results", seed=21)
    assert report["config"]["model"] == "linear_bigram_seed21" and report["config"]["seed"] == 21
    pipeline = joblib.load(tmp_path / "models" / "linear_bigram_seed21.joblib")
    assert pipeline.named_steps["clf"].random_state == 21
    assert (tmp_path / "results" / "metrics_linear_bigram_seed21.json").exists()
    assert not (tmp_path / "models" / "linear_bigram.joblib").exists()
