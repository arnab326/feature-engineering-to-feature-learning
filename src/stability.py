"""E9: how much DistilBERT's Integrated Gradients scores change between n_steps 50 and 200.

Reads the two E6 IG files that `python -m src.explain_transformer --e6 --n-steps N` writes and
never loads a model. For each of the 40 entries (20 E6 ids, original and revised) it reports the
Spearman rank correlation of the word scores, Jaccard@10 of the two top-10 sets (ranked as in E7,
overlap.top_k), and both runs' convergence deltas, absolute and as a share of the logit gap between
the review and the baseline. Words neither run scored (past the token limit) are left out.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data
from src.explain_linear import EXPLANATIONS_DIR
from src.overlap import eligible, top_k

STEPS = (50, 200)
K = 10
OUTPUT = "stability.csv"
COLUMNS = ["doc_id", "version", "n_scored", "spearman", "jaccard_at_10", "delta_50", "delta_200", "delta_ratio_50", "delta_ratio_200"]


def ig_file(n_steps: int) -> str:
    """Return the path under results/ of the E6 IG file for n_steps."""
    return f"{EXPLANATIONS_DIR}/e6_ig_distilbert_pad_steps{n_steps}.json"


def spearman(a: list[float | None], b: list[float | None]) -> float:
    """Return the Spearman correlation of two score lists over words both scored; NaN if either is constant."""
    both = [i for i in eligible(a) if b[i] is not None]
    ranks = [pd.Series([s[i] for i in both]).rank(method="average").to_numpy() for s in (a, b)]
    if len(both) < 2 or any(r.std() == 0 for r in ranks):
        return float("nan")
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])  # Pearson of average ranks, without scipy


def jaccard_at_k(a: list[float | None], b: list[float | None], k: int = K) -> float:
    """Return |top-k of a and of b in common| / |their union|."""
    first, second = set(top_k(a, k)), set(top_k(b, k))
    return len(first & second) / len(first | second)


def delta_ratio(meta: dict) -> float:
    """Return |convergence delta| / |target logit - baseline target logit|."""
    return abs(meta["convergence_delta"]) / max(abs(meta["logit_target"] - meta["baseline_logit_target"]), 1e-12)


def entry_row(low: dict, high: dict) -> dict:
    """Return one stability row for the same entry explained at the lower and the higher n_steps."""
    key = (low["id"], low["version"])
    if key != (high["id"], high["version"]):
        raise ValueError(f"entries out of step: {key} vs {(high['id'], high['version'])}")
    if low["tokens"] != high["tokens"] or low["predicted"] != high["predicted"]:
        raise ValueError(f"{key}: words or predicted class differ between the two runs")
    if eligible(low["scores"]) != eligible(high["scores"]):
        raise ValueError(f"{key}: unscored words differ between the two runs")
    values = [
        low["id"], low["version"], len(eligible(low["scores"])),
        spearman(low["scores"], high["scores"]), jaccard_at_k(low["scores"], high["scores"]),
        low["meta"]["convergence_delta"], high["meta"]["convergence_delta"],
        delta_ratio(low["meta"]), delta_ratio(high["meta"]),
    ]
    return dict(zip(COLUMNS, values))


def load_documents(path: Path) -> list[dict]:
    """Return the entries of one E6 explanation file, in file order."""
    return json.loads(path.read_text(encoding="utf-8"))["documents"]


def stability_table(results_dir: Path = config.RESULTS_DIR, steps: tuple[int, int] = STEPS) -> pd.DataFrame:
    """Return one stability row per entry of the two IG files."""
    low, high = (load_documents(results_dir / ig_file(n)) for n in steps)
    if len(low) != len(high):
        raise ValueError(f"the two IG files hold {len(low)} and {len(high)} entries")
    return pd.DataFrame([entry_row(a, b) for a, b in zip(low, high)], columns=COLUMNS)


def main() -> None:
    """Return nothing; write results/stability.csv for the 40 E6 entries and a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.perf_counter()
    run = {
        "seed": config.SEED,
        "steps": list(STEPS),
        "k": K,
        "sources": [f"results/{ig_file(n)}" for n in STEPS],
        "ranking": "top-k toward the predicted class, ties by position (overlap.top_k); unscored words excluded",
        "spearman": "Pearson correlation of average ranks (pandas rank, numpy corrcoef); NaN if either side is constant",
    }
    print("config:", run)
    table = stability_table()
    path = config.RESULTS_DIR / OUTPUT
    table.to_csv(path, index=False, lineterminator="\n")
    summary = table[["spearman", "jaccard_at_10"]].agg(["mean", "min"])
    print(summary.to_string())
    run["rows"] = len(table)
    run["nan_spearman"] = int(table["spearman"].isna().sum())
    run["outputs"] = [path.relative_to(config.ROOT).as_posix()]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, "stability_run_log.json")


if __name__ == "__main__":
    main()
