"""Shared seed, label map and paths, imported by everything else in the project."""

import random
from pathlib import Path

SEED: int = 13
LABELS: dict[int, str] = {0: "negative", 1: "positive"}

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MODELS_DIR: Path = ROOT / "models"
RESULTS_DIR: Path = ROOT / "results"
DEMO_JSON: Path = ROOT / "web" / "public" / "data" / "demo.json"


def set_seeds() -> None:
    """Return nothing; seed random, numpy and torch with SEED."""
    import numpy as np
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
