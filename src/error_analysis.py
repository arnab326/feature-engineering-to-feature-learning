"""Error analysis: where E2 and E3 disagree on the original test set, with samples for hand annotation.

Approved 2026-12-15 as an exception to rule 5: the samples are drawn from cells defined by test
correctness, and are never used to choose, tune or select anything. Two steps:

  python -m src.error_analysis --predict   # touches the test set: run once
  python -m src.error_analysis             # reads results/test_predictions.csv only

The first predicts every review in test/original with both main-seed models and must reproduce
E4's confusion matrices and McNemar cells in results/metrics.csv exactly. The second counts the
four agreement cells, draws up to 10 ids from each disagreement cell with random.Random(SEED), and
writes them to a markdown table with an empty cause column. It refuses to overwrite a file in
which any cause has been filled in.
"""

import argparse
import random
import re
import time
from pathlib import Path

import pandas as pd

from src import config, data
from src.occlusion import load_predictor

MODELS = ("linear_bigram", "distilbert")  # E2 and E3 at the main seed
EXPERIMENT_NAMES = {"linear_bigram": "E2", "distilbert": "DistilBERT"}
SPLIT, VERSION = "test", "original"
N_SAMPLES = 10
PREDICTIONS = "test_predictions.csv"
CELLS = "error_cells.csv"
SAMPLES = "error_samples.md"
PREDICTION_COLUMNS = ["id", "label", "model", "predicted", "confidence"]
CELL_NAMES = {  # (linear_bigram correct, distilbert correct) -> cell
    (True, True): "both_correct",
    (True, False): "only_linear_bigram_correct",
    (False, True): "only_distilbert_correct",
    (False, False): "both_wrong",
}
MCNEMAR_KEYS = {  # cell -> metrics.csv McNemar metric, for the pair written as "distilbert|linear_bigram"
    "both_correct": "mcnemar_both_correct",
    "only_distilbert_correct": "mcnemar_only_a_correct",
    "only_linear_bigram_correct": "mcnemar_only_b_correct",
    "both_wrong": "mcnemar_both_wrong",
}
DISAGREEMENTS = ("only_distilbert_correct", "only_linear_bigram_correct")
UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def predict(texts: list[str], labels: list[int], ids: list[int], models_dir: Path = config.MODELS_DIR) -> pd.DataFrame:
    """Return one row per model and review: id, true label, predicted class and its probability."""
    rows = []
    for model in MODELS:
        proba = load_predictor(model, models_dir)[0](texts)
        for doc_id, label, p in zip(ids, labels, proba, strict=True):
            predicted = int(p.argmax())
            rows.append(dict(zip(PREDICTION_COLUMNS, [doc_id, label, model, predicted, float(p[predicted])])))
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def correctness(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return one row per id with the true label and whether each model was correct."""
    table = predictions.assign(correct=predictions["predicted"] == predictions["label"])
    wide = table.pivot(index="id", columns="model", values="correct")
    return wide[list(MODELS)].astype(bool)


def cell_of(row: pd.Series) -> str:
    """Return the agreement cell of one id's correctness row."""
    return CELL_NAMES[(bool(row["linear_bigram"]), bool(row["distilbert"]))]


def cells(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the four agreement cells with their counts, in a fixed order."""
    assigned = correctness(predictions).apply(cell_of, axis=1)
    rows = [{"cell": name, "linear_bigram_correct": lb, "distilbert_correct": db, "count": int((assigned == name).sum())}
            for (lb, db), name in CELL_NAMES.items()]
    return pd.DataFrame(rows, columns=["cell", "linear_bigram_correct", "distilbert_correct", "count"])


def _expected(metrics: pd.DataFrame, model: str, metric: str) -> float:
    """Return one value from metrics.csv for the main seed on test/original."""
    found = metrics[(metrics["model"] == model) & (metrics["split"] == SPLIT) & (metrics["version"] == VERSION)
                    & (metrics["seed"] == config.SEED) & (metrics["metric"] == metric)]
    if len(found) != 1:
        raise ValueError(f"metrics.csv has {len(found)} rows for {model} {metric}")
    return float(found["value"].iloc[0])


def check_against_metrics(predictions: pd.DataFrame, metrics_path: Path = config.RESULTS_DIR / "metrics.csv") -> None:
    """Return nothing; raise unless the confusion matrices and the four cells equal E4's."""
    metrics = pd.read_csv(metrics_path)
    for model in MODELS:
        part = predictions[predictions["model"] == model]
        for true, true_name in config.LABELS.items():
            for pred, pred_name in config.LABELS.items():
                count = int(((part["label"] == true) & (part["predicted"] == pred)).sum())
                expected = _expected(metrics, model, f"confusion_true_{true_name}_predicted_{pred_name}")
                if count != expected:
                    raise ValueError(f"{model}: {count} true {true_name} predicted {pred_name}, E4 had {expected:g}")
    for row in cells(predictions).itertuples():
        expected = _expected(metrics, "distilbert|linear_bigram", MCNEMAR_KEYS[row.cell])
        if row.count != expected:
            raise ValueError(f"{row.cell}: {row.count}, E4 had {expected:g}")


def sample_cell(ids: list[int], n: int = N_SAMPLES, seed: int = config.SEED) -> list[int]:
    """Return up to n ids drawn from a cell with random.Random(seed), sorted; all of them if n or fewer."""
    pool = sorted(ids)
    return pool if len(pool) <= n else sorted(random.Random(seed).sample(pool, n))


def cell_text(value: str) -> str:
    """Return text safe for one markdown table cell: pipes escaped, line breaks and runs of spaces collapsed."""
    return re.sub(r"\s+", " ", value).strip().replace("|", "\\|")


def filled_causes(markdown: str) -> list[str]:
    """Return the ids of table rows whose last (cause) cell is not empty."""
    filled = []
    for line in markdown.splitlines():
        parts = UNESCAPED_PIPE.split(line)
        if len(parts) > 2 and parts[1].strip().isdigit() and parts[-2].strip():
            filled.append(parts[1].strip())
    return filled


def samples_markdown(predictions: pd.DataFrame, texts: dict[int, str]) -> str:
    """Return the markdown file: one table per disagreement cell, cause left empty."""
    assigned = correctness(predictions).apply(cell_of, axis=1)
    by_model = {m: predictions[predictions["model"] == m].set_index("id") for m in MODELS}
    lines = [
        "# Error analysis samples",
        "",
        f"Generated by `python -m src.error_analysis` from `results/{PREDICTIONS}`: test/original, seed "
        f"{config.SEED}, models {', '.join(MODELS)}. Up to {N_SAMPLES} ids per cell, drawn with "
        f"`random.Random({config.SEED})` from the cell's sorted ids. Confidence is the probability of the "
        "predicted class. The cause column is for hand annotation.",
    ]
    header = "| id | true label | E2 prediction | E2 confidence | DistilBERT prediction | DistilBERT confidence | text | cause |"
    for cell in DISAGREEMENTS:
        ids = [int(i) for i in assigned.index[assigned == cell]]
        chosen = sample_cell(ids)
        lines += ["", f"## {cell} ({len(chosen)} of {len(ids)})", "", header, "|" + "---|" * 8]
        for doc_id in chosen:
            lb, db = by_model["linear_bigram"].loc[doc_id], by_model["distilbert"].loc[doc_id]
            values = [str(doc_id), config.LABELS[int(lb["label"])], config.LABELS[int(lb["predicted"])],
                      f"{lb['confidence']:.4f}", config.LABELS[int(db["predicted"])], f"{db['confidence']:.4f}",
                      cell_text(texts[doc_id]), ""]
            lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def write_samples(content: str, path: Path) -> Path:
    """Return path after writing content; raise if an existing file has any cause filled in."""
    if path.exists() and (filled := filled_causes(path.read_text(encoding="utf-8"))):
        raise FileExistsError(f"{path} has causes filled in for ids {filled}; move or delete it by hand first")
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def run_predict(run: dict) -> list[Path]:
    """Return the written paths; predict test/original with both models and check against E4."""
    texts, labels, ids = data.load_split(SPLIT, VERSION)
    predictions = predict(texts, labels, ids)
    check_against_metrics(predictions)
    path = config.RESULTS_DIR / PREDICTIONS
    predictions.to_csv(path, index=False, lineterminator="\n")
    run["n_reviews"] = len(ids)
    return [path]


def run_analysis(run: dict) -> list[Path]:
    """Return the written paths; count cells and write the samples from saved predictions."""
    predictions = pd.read_csv(config.RESULTS_DIR / PREDICTIONS)  # raises if --predict has not been run
    check_against_metrics(predictions)
    table = cells(predictions)
    cells_path = config.RESULTS_DIR / CELLS
    table.to_csv(cells_path, index=False, lineterminator="\n")
    print(table.to_string(index=False))
    texts, _, ids = data.load_split(SPLIT, VERSION)
    samples_path = write_samples(samples_markdown(predictions, dict(zip(ids, texts))), config.RESULTS_DIR / SAMPLES)
    run["cells"] = dict(zip(table["cell"], table["count"].astype(int)))
    return [cells_path, samples_path]


def main() -> None:
    """Return nothing; with --predict save test/original predictions, otherwise write cells and samples."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predict", action="store_true", help="predict test/original with both models (touches the test set)")
    args = parser.parse_args()
    start = time.perf_counter()
    config.set_seeds(config.SEED)
    run = {"seed": config.SEED, "models": list(MODELS), "split": SPLIT, "version": VERSION, "device": "cpu",
           "step": "predict" if args.predict else "cells and samples", "n_samples_per_cell": N_SAMPLES}
    print("config:", run)
    paths = run_predict(run) if args.predict else run_analysis(run)
    run["checked_against"] = "results/metrics.csv: E4 confusion matrices and McNemar cells, seed 13, test/original"
    run["outputs"] = [p.relative_to(config.ROOT).as_posix() for p in paths]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, f"error_analysis{'_predict' if args.predict else ''}_run_log.json")


if __name__ == "__main__":
    main()
