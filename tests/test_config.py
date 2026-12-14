"""Tests for src/config.py; nothing is downloaded."""

import random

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
