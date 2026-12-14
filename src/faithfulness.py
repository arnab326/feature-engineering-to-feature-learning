"""E8: comprehensiveness and sufficiency (DeYoung et al., 2020) of each explanation's top-k words.

Comprehensiveness = p(y | x) - p(y | x with the top-k words removed); sufficiency = p(y | x) -
p(y | only the top-k words kept), where y is the model's prediction on the full review. Removing
words is one helper, remove_words, used identically for both models: it deletes the words'
characters and the edited text goes through the whole saved pipeline again (vectoriser and
logistic regression, or tokeniser and DistilBERT). Features are never zeroed. Punctuation and
spaces are not words and stay. Top-k is ranked as in E7 (overlap.top_k). A random baseline removes
k randomly drawn scored words instead, averaged over a fixed number of seeded draws. Only the
original version of each E6 document is used.
"""

import argparse
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import torch
from matplotlib.figure import Figure

from src import config, data
from src.explain_linear import word_spans
from src.occlusion import ProbaFn, load_predictor
from src.overlap import SOURCES, eligible, load_entries, top_k, words

K_LABELS = ("1", "5", "10", "20%")  # "20%" is ceil(0.2 x the review's words)
N_DRAWS = 20  # random top-k sets per document and k
PROBA_TOLERANCE = 1e-5  # recomputed vs stored E6 probability of the predicted class
MODELS = ("linear_bigram", "distilbert")
RANDOM = "random"
MEASURES = ("comprehensiveness", "sufficiency")
OUTPUT = "faithfulness.csv"
COLUMNS = ["doc_id", "model", "method", "k_label", "k", *MEASURES]


def remove_words(text: str, positions: Sequence[int]) -> str:
    """Return text with the characters of the \\w+ words at the given positions deleted."""
    drop = set(positions)
    pieces, last = [], 0
    for index, (start, end) in enumerate(word_spans(text)):
        if index in drop:
            pieces.append(text[last:start])
            last = end
    return "".join(pieces) + text[last:]


def keep_words(text: str, positions: Sequence[int]) -> str:
    """Return text with every \\w+ word except those at the given positions deleted."""
    keep = set(positions)
    return remove_words(text, [i for i in range(len(word_spans(text))) if i not in keep])


def resolve_k(label: str, n_words: int, n_scored: int) -> int:
    """Return the number of words a k label stands for, capped at the scored words."""
    k = math.ceil(0.2 * n_words) if label.endswith("%") else int(label)
    return min(k, n_scored)


def measure(predict_proba: ProbaFn, text: str, predicted: int, full: float, chosen: list[list[int]]) -> list[tuple[float, float]]:
    """Return (comprehensiveness, sufficiency) for each set of chosen positions, from one batched call."""
    texts = [remove_words(text, c) for c in chosen] + [keep_words(text, c) for c in chosen]
    proba = predict_proba(texts)[:, predicted]
    n = len(chosen)
    return [(float(full - proba[i]) + 0.0, float(full - proba[n + i]) + 0.0) for i in range(n)]


def full_prediction(predict_proba: ProbaFn, text: str, entry: dict) -> tuple[int, float, float]:
    """Return (predicted class, its probability, gap to the stored E6 probability); raise if they disagree."""
    proba = predict_proba([text])[0]
    predicted = int(proba.argmax())
    gap = abs(float(proba[predicted]) - entry["proba"])
    if predicted != entry["predicted"] or gap > PROBA_TOLERANCE:
        raise ValueError(f"id {entry['id']}: model output differs from the E6 file (gap {gap})")
    return predicted, float(proba[predicted]), gap


def _row(doc_id: int, model: str, method: str, label: str, k: int, values: tuple[float, float]) -> dict:
    """Return one table row."""
    return dict(zip(COLUMNS, [doc_id, model, method, label, k, *values]))


def document_rows(predict_proba: ProbaFn, text: str, entry: dict, model: str, method: str) -> tuple[list[dict], float]:
    """Return (one row per k for one explanation, probability gap to the E6 file)."""
    if entry["tokens"] != words(text):
        raise ValueError(f"id {entry['id']}: explanation words differ from the document's words")
    predicted, full, gap = full_prediction(predict_proba, text, entry)
    n_scored = len(eligible(entry["scores"]))
    ks = [resolve_k(label, len(entry["tokens"]), n_scored) for label in K_LABELS]
    values = measure(predict_proba, text, predicted, full, [top_k(entry["scores"], k) for k in ks])
    return [_row(entry["id"], model, method, label, k, v) for label, k, v in zip(K_LABELS, ks, values)], gap


def random_rows(predict_proba: ProbaFn, text: str, entry: dict, model: str, rng: random.Random, draws: int) -> list[dict]:
    """Return one row per k: the mean of both measures over `draws` random sets of k scored words."""
    predicted, full, _ = full_prediction(predict_proba, text, entry)
    scored = eligible(entry["scores"])
    rows = []
    for label in K_LABELS:
        k = resolve_k(label, len(entry["tokens"]), len(scored))
        values = measure(predict_proba, text, predicted, full, [sorted(rng.sample(scored, k)) for _ in range(draws)])
        means = tuple(sum(v[i] for v in values) / draws for i in range(2))
        rows.append(_row(entry["id"], model, RANDOM, label, k, means))
    return rows


def faithfulness_table(
    documents: list[dict], predictors: dict[str, ProbaFn], draws: int = N_DRAWS, results_dir: Path = config.RESULTS_DIR
) -> tuple[pd.DataFrame, float]:
    """Return (rows for every document, source and k, plus the random baseline; largest probability gap)."""
    documents = sorted(documents, key=lambda d: d["id"])
    rows, gaps = [], [0.0]
    for model, method, name in SOURCES:
        entries = load_entries(results_dir / name)
        for d in documents:
            found, gap = document_rows(predictors[model], d["original"], entries[d["id"]], model, method)
            rows += found
            gaps.append(gap)
    for model in predictors:
        name = next(f for m, _, f in SOURCES if m == model)
        entries = load_entries(results_dir / name)
        rng = random.Random(config.SEED)  # one stream per model, documents in id order
        for d in documents:
            rows += random_rows(predictors[model], d["original"], entries[d["id"]], model, rng, draws)
    return pd.DataFrame(rows, columns=COLUMNS), max(gaps)


def curve_figure(table: pd.DataFrame, measure_name: str, path: Path) -> Path:
    """Return the path of a line chart of one measure's mean over documents against k."""
    figure = Figure(figsize=(6, 4))
    ax = figure.add_subplot()
    colours = {model: f"C{i}" for i, model in enumerate(MODELS)}
    markers = {"contribution": "o", "integrated_gradients": "o", "occlusion": "s", RANDOM: "x"}
    means = table.groupby(["model", "method", "k_label"], sort=False)[measure_name].mean()
    for model, method in table[["model", "method"]].drop_duplicates().itertuples(index=False):
        values = [means[(model, method, label)] for label in K_LABELS]
        style = "--" if method == RANDOM else "-"
        ax.plot(K_LABELS, values, style, marker=markers[method], color=colours[model], label=f"{model} / {method}")
    ax.set_xlabel("k (words removed or kept)")
    ax.set_ylabel(f"mean {measure_name}")
    ax.set_title(f"E8: {measure_name}, {table['doc_id'].nunique()} test documents (original)")
    ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1.0))  # outside, so no line is hidden
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path


def main() -> None:
    """Return nothing; write results/faithfulness.csv, two figures and a run log for the 20 E6 documents."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    args = parser.parse_args()
    start = time.perf_counter()
    config.set_seeds(config.SEED)
    torch.use_deterministic_algorithms(True)
    documents = data.load_selection()
    run = {
        "seed": config.SEED,
        "k_labels": list(K_LABELS),
        "random_draws": args.draws,
        "documents": f"results/{data.SELECTION_FILE}: {len(documents)} ids, original version",
        "sources": [{"model": m, "method": t, "file": f"results/{f}"} for m, t, f in SOURCES],
        "removal": "delete the \\w+ words' characters, keep punctuation and spaces, re-run the full saved pipeline",
        "device": "cpu",
    }
    print("config:", run)
    predictors = {model: load_predictor(model)[0] for model in MODELS}
    table, gap = faithfulness_table(documents, predictors, args.draws)
    path = config.RESULTS_DIR / OUTPUT
    table.to_csv(path, index=False, lineterminator="\n")
    print(table.groupby(["model", "method", "k_label"], sort=False)[list(MEASURES)].mean().to_string())
    figures = [curve_figure(table, m, config.RESULTS_DIR / "figures" / f"faithfulness_{m}.png") for m in MEASURES]
    run["rows"] = len(table)
    run["max_gap_to_e6_proba"] = gap
    run["outputs"] = [p.relative_to(config.ROOT).as_posix() for p in [path, *figures]]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, "faithfulness_run_log.json")


if __name__ == "__main__":
    main()
