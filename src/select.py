"""F1: chi-square feature selection on binary term presence, fitted on the training split only.

For each class the terms are tested one-vs-rest with Pearson's chi-square on the 2x2 table of
documents (term present or absent, in the class or not). sklearn.feature_selection.chi2 is not
used: it leaves out the two term-absent cells. Only terms that occur in the class more often than
independence would give are ranked for it, so with two classes the direction of the association
decides which class a term belongs to.

Ours, not taken from a paper: unigrams matched with \\w+ (the word definition of the explanation
files), lowercased, no stop-word list, no minimum document frequency, the top 50 per class.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.feature_extraction.text import CountVectorizer

from src import config, data
from src.explain_linear import WORD

TOP = 50
FIGURE_TOP = 20


def check_training_only(texts: list[str], train_texts: list[str]) -> None:
    """Return nothing; raise if texts are more than the training split holds or are not all from it."""
    if len(texts) > len(train_texts):
        raise AssertionError(
            f"LEAKAGE: chi-square was handed {len(texts)} documents, the training split holds {len(train_texts)}"
        )
    outside = set(texts) - set(train_texts)
    if outside:
        raise AssertionError(f"LEAKAGE: {len(outside)} documents handed to chi-square are not in the training split")


def pearson_chi2(in_class: np.ndarray, with_term: np.ndarray, class_size: int, n: int) -> np.ndarray:
    """Return Pearson's chi-square of each term's 2x2 table; 0 where a row or column of it is empty."""
    a = np.asarray(in_class, dtype=float)  # term and class
    b = np.asarray(with_term, dtype=float) - a  # term, other class
    c = class_size - a  # class, no term
    d = n - a - b - c  # neither
    denominator = (a + b) * (c + d) * (a + c) * (b + d)
    numerator = n * (a * d - b * c) ** 2
    return np.divide(numerator, denominator, out=np.zeros_like(a), where=denominator > 0)


def class_statistics(texts: list[str], labels: list[int], classes: list[int]) -> dict:
    """Return the vocabulary and, per class and term, chi-square, document counts and association direction."""
    vectoriser = CountVectorizer(binary=True, token_pattern=WORD.pattern)
    matrix = vectoriser.fit_transform(texts)
    y = np.asarray(labels)
    sizes = np.array([int((y == key).sum()) for key in classes])
    if sizes.min() == 0 or sizes.sum() != len(y):
        raise ValueError(f"labels must cover exactly the classes {classes}, each at least once")
    with_term = np.asarray(matrix.sum(axis=0)).ravel()
    in_class = np.vstack([np.asarray(matrix[y == key].sum(axis=0)).ravel() for key in classes])
    n = len(texts)
    return {
        "terms": [str(term) for term in vectoriser.get_feature_names_out()],
        "with_term": with_term,
        "in_class": in_class,
        "class_sizes": sizes,
        "chi2": np.vstack([pearson_chi2(row, with_term, size, n) for row, size in zip(in_class, sizes)]),
        "positive": in_class * n > with_term[None, :] * sizes[:, None],  # more often than independence
    }


def top_terms(statistics: dict, names: dict[int, str], top: int = TOP) -> list[dict]:
    """Return the top positively associated terms of every class, by chi-square, ties by term."""
    rows = []
    for index, key in enumerate(sorted(names)):
        chi2 = statistics["chi2"][index]
        candidates = np.flatnonzero(statistics["positive"][index])
        ranked = sorted(candidates, key=lambda j: (-chi2[j], statistics["terms"][j]))[:top]
        rows += [
            {
                "term": statistics["terms"][j],
                "class": names[key],
                "label": key,
                "chi2": float(chi2[j]),
                "rank": rank,
                "documents_with_term": int(statistics["with_term"][j]),
                "documents_with_term_in_class": int(statistics["in_class"][index][j]),
            }
            for rank, j in enumerate(ranked, start=1)
        ]
    return rows


def class_figure(rows: list[dict], path: Path, title: str) -> Path:
    """Return the path of a horizontal bar chart of one class's terms, highest chi-square on top."""
    ordered = rows[::-1]
    figure = Figure(figsize=(6, 0.25 * len(ordered) + 1))
    axis = figure.subplots()
    axis.barh(range(len(ordered)), [row["chi2"] for row in ordered])
    axis.set_yticks(range(len(ordered)), [row["term"] for row in ordered], fontsize=8)
    axis.set_xlabel("chi-square (binary presence, this class against the rest)")
    axis.set_title(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path


def load_training(dataset: str) -> tuple[list[str], list[int]]:
    """Return (texts, labels) of a dataset's training split, the only data F1 reads."""
    texts, labels, _ = data.load_dataset_split(dataset, "train")
    return texts, labels


def selection(dataset: str, texts: list[str], labels: list[int], train_texts: list[str], top: int = TOP) -> dict:
    """Return the content of chi2_selected_<dataset>.json, after checking texts are training documents."""
    check_training_only(texts, train_texts)
    names = config.dataset_config(dataset).labels
    statistics = class_statistics(texts, labels, sorted(names))
    return {
        "dataset": dataset,
        "seed": config.SEED,
        "split": "train",
        "statistic": "Pearson chi-square, 2x2 document table, each class against the rest, no continuity correction",
        "vectoriser": {"class": "CountVectorizer", "binary": True, "token_pattern": WORD.pattern, "lowercase": True},
        "ranking": "positively associated terms only, by chi-square, ties by term",
        "n_documents": len(texts),
        "class_counts": {names[key]: int(size) for key, size in zip(sorted(names), statistics["class_sizes"])},
        "vocabulary_size": len(statistics["terms"]),
        "top_per_class": top,
        "terms": top_terms(statistics, names, top),
    }


def write_outputs(content: dict, results_dir: Path, figure_top: int = FIGURE_TOP) -> list[Path]:
    """Return the paths of the selection file and one top-terms figure per class."""
    dataset = content["dataset"]
    paths = [data.write_json(content, results_dir / f"chi2_selected_{dataset}.json")]
    for name in content["class_counts"]:
        rows = [row for row in content["terms"] if row["class"] == name][:figure_top]
        title = f"{dataset}: top {len(rows)} chi-square terms, {name}"
        paths.append(class_figure(rows, results_dir / "figures" / f"chi2_{dataset}_{name}.png", title))
    return paths


def main() -> None:
    """Return nothing; select the terms of one dataset and write the file, figures and run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    parser.add_argument("--top", type=int, default=TOP, help="terms kept per class (our choice)")
    args = parser.parse_args()
    start = time.perf_counter()
    config.set_seeds()
    texts, labels = load_training(args.dataset)
    run = {
        "dataset": args.dataset,
        "seed": config.SEED,
        "data_used": "train/original" if args.dataset == "sentiment" else f"{args.dataset} train",
        "split_sizes": {"train": len(texts)},
        "top_per_class": args.top,
        "figure_top": FIGURE_TOP,
    }
    print("config:", run)
    content = selection(args.dataset, texts, labels, load_training(args.dataset)[0], args.top)
    paths = write_outputs(content, config.RESULTS_DIR)
    run["vocabulary_size"] = content["vocabulary_size"]
    run["outputs"] = [p.relative_to(config.ROOT).as_posix() for p in paths]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    for name in content["class_counts"]:
        print(f"{name}:", ", ".join(r["term"] for r in content["terms"] if r["class"] == name and r["rank"] <= 10))
    print("vocabulary:", content["vocabulary_size"])
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, f"select_run_log_{args.dataset}.json")


if __name__ == "__main__":
    main()
