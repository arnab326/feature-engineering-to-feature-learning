"""Tests for src/config.py; nothing is downloaded."""

import random

import numpy as np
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
