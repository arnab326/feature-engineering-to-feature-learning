"""Tests for src/config.py; nothing is downloaded."""

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src import config


def test_seed_and_labels() -> None:
    """Return nothing; check the fixed seed and label map."""
    assert config.SEED == 13
    assert config.LABELS == {0: "negative", 1: "positive"}


def test_set_seeds_repeats_draws() -> None:
    """Return nothing; check that reseeding reproduces all three generators."""

    def draw() -> tuple[float, float, float]:
        config.set_seeds()
        return random.random(), float(np.random.rand()), torch.rand(1).item()

    assert draw() == draw()


def test_seed_list_and_names() -> None:
    """Return nothing; the main seed is in SEEDS and keeps the plain model name."""
    assert config.SEED in config.SEEDS and len(set(config.SEEDS)) == len(config.SEEDS)
    assert config.seed_suffix(config.SEED) == ""
    assert config.seed_suffix(21) == "_seed21"


def test_unlisted_seed_is_refused() -> None:
    """Return nothing; a seed outside SEEDS raises everywhere it could slip in."""
    with pytest.raises(ValueError):
        config.set_seeds(7)
    with pytest.raises(ValueError):
        config.seed_suffix(7)


def test_other_seed_gives_other_draws() -> None:
    """Return nothing; set_seeds(21) is not the same as set_seeds()."""
    config.set_seeds()
    first = torch.rand(1).item()
    config.set_seeds(21)
    assert torch.rand(1).item() != first


def test_dataset_registry_keeps_phase_1_paths() -> None:
    """Return nothing; sentiment keeps its labels and paths, ag_news has four classes."""
    sentiment, ag_news = config.DATASETS["sentiment"], config.DATASETS["ag_news"]
    assert sentiment.labels is config.LABELS
    assert sentiment.data_dir == config.RAW_DATA_DIR / "counterfactually-augmented-data"
    assert sentiment.models_dir == config.MODELS_DIR and sentiment.transformer_name == "distilbert"
    assert ag_news.labels == {0: "world", 1: "sports", 2: "business", 3: "sci_tech"}
    assert ag_news.models_dir.parent == config.MODELS_DIR  # nested, out of evaluate's glob
    with pytest.raises(ValueError):
        config.dataset_config("imdb")


def test_load_transformer(tiny_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Return nothing; a saved model loads in eval mode and a wrong class count is refused."""
    for name, labels in (("two", {0: "a", 1: "b"}), ("four", config.DATASETS["ag_news"].labels)):
        entry = config.DatasetConfig(labels, tiny_dir, tiny_dir.parent, tiny_dir.name)
        monkeypatch.setitem(config.DATASETS, name, entry)
    model, tokenizer = config.load_transformer("two")
    assert not model.training and tokenizer.is_fast
    with pytest.raises(ValueError):
        config.load_transformer("four")
    with pytest.raises(FileNotFoundError):
        config.load_transformer("two", seed=21)


def test_environment_overrides_and_display_path(tmp_path: Path) -> None:
    """Return nothing; FL_*_DIR move the roots and run logs still say models/ and data/."""
    code = (
        "from src import config\n"
        "print(config.MODELS_DIR); print(config.RAW_DATA_DIR)\n"
        "print(config.display_path(config.MODELS_DIR / 'distilbert'))\n"
        "print(config.display_path(config.RAW_DATA_DIR / 'ag_news'))\n"
        "print(config.display_path(config.RESULTS_DIR / 'x.json'))"
    )
    env = {**os.environ, "FL_DATA_DIR": str(tmp_path / "d"), "FL_MODELS_DIR": str(tmp_path / "m")}
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, env=env, check=True, capture_output=True, text=True)
    models, raw, *shown = out.stdout.splitlines()
    assert Path(models) == (tmp_path / "m").resolve() and Path(raw) == (tmp_path / "d").resolve() / "raw"
    assert shown == ["models/distilbert", "data/raw/ag_news", "results/x.json"]
