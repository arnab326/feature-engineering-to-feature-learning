"""F2 (RQ4): do the chi-square words and the transformer's attributions point at the same words?

Reads results/chi2_selected_<dataset>.json and DistilBERT explanation files; no transformer is
loaded. Only original-version entries are used. A word's attribution is the mean absolute score of
its occurrences within a document, averaged over the documents that hold it; words without a score
(null) are left out, and the files' "unassigned" share is never counted. The shared vocabulary is
the selected terms scored in at least MIN_DOCUMENTS documents.

Reported: Spearman rho (stability.spearman) between chi-square and attribution, and top-k overlap
with its chance baseline k / |shared vocabulary|, null when k is not below that size.

Validity check (sentiment only): chi-square against the absolute unigram coefficient of the
engineered pipeline, on the whole unigram vocabulary and on the selected terms, with how often the
coefficient's sign matches the class of the selected term. It reads no test data. The warning
floor, MIN_VALIDITY_RHO, is ours.
"""

import argparse
import json
import math
import time
from pathlib import Path

import joblib
from matplotlib.figure import Figure

from src import config, data, select
from src.explain_linear import EXPLANATIONS_DIR, MODEL as LINEAR_MODEL, WORD
from src.stability import spearman

KS = (10, 20, 50)
MIN_DOCUMENTS = 3
MIN_VALIDITY_RHO = 0.5
HEADLINE = "integrated_gradients"
SOURCE_FILES = {"integrated_gradients": "ig_distilbert_pad_steps50", "occlusion": "occlusion_distilbert"}
SCHEMA = ("tokens", "scores", "predicted", "proba", "meta")


def source_paths(dataset: str, sample: int | None, results_dir: Path = config.RESULTS_DIR) -> dict[str, Path]:
    """Return the explanation file of each attribution method: the E6 files, or a --sample run's."""
    if sample is None:
        if dataset != "sentiment":
            raise ValueError(f"there are no E6 files for {dataset}; pass --sample")
        prefix = "e6_"
    else:
        prefix = f"sample{sample}_" + ("" if dataset == "sentiment" else f"{dataset}_")
    return {method: results_dir / EXPLANATIONS_DIR / f"{prefix}{name}.json" for method, name in SOURCE_FILES.items()}


def load_entries(path: Path) -> list[dict]:
    """Return the original-version entries of one explanation file, after checking their schema."""
    entries = [e for e in json.loads(path.read_text(encoding="utf-8"))["documents"] if e["version"] == "original"]
    for entry in entries:
        if any(key not in entry for key in SCHEMA) or len(entry["tokens"]) != len(entry["scores"]):
            raise ValueError(f"{path.name}, id {entry.get('id')}: not the explanation schema")
        if not all(WORD.fullmatch(token) for token in entry["tokens"]):
            raise ValueError(f"{path.name}, id {entry['id']}: tokens are not word_spans words")
    if len({e["id"] for e in entries}) != len(entries):
        raise ValueError(f"{path.name}: an id appears twice")
    return entries


def word_attributions(entries: list[dict]) -> dict[str, tuple[float, int]]:
    """Return word -> (mean over documents of its mean absolute score there, number of documents)."""
    per_word: dict[str, list[float]] = {}
    for entry in entries:
        here: dict[str, list[float]] = {}
        for token, score in zip(entry["tokens"], entry["scores"]):
            if score is not None:
                here.setdefault(token.lower(), []).append(abs(score))
        for word, scores in here.items():
            per_word.setdefault(word, []).append(sum(scores) / len(scores))
    return {word: (sum(means) / len(means), len(means)) for word, means in per_word.items()}


def selected_chi2(selected: list[dict]) -> dict[str, float]:
    """Return term -> chi-square; a term selected for several classes keeps its largest value."""
    values: dict[str, float] = {}
    for row in selected:
        values[row["term"]] = max(row["chi2"], values.get(row["term"], 0.0))
    return values


def ranking(values: dict[str, float]) -> list[str]:
    """Return the words from highest to lowest value, ties by word."""
    return sorted(values, key=lambda word: (-values[word], word))


def topk_overlap(chi2: dict[str, float], attribution: dict[str, float], k: int) -> dict:
    """Return the share of the two top-k sets in common and its chance level; null if k covers everything."""
    size = len(chi2)
    if k >= size:
        return {"k": k, "overlap": None, "chance": None}
    common = set(ranking(chi2)[:k]) & set(ranking(attribution)[:k])
    return {"k": k, "overlap": len(common) / k, "chance": k / size}


def rho(a: list[float], b: list[float]) -> float | None:
    """Return Spearman's rho as stability.py computes it, or None where it is undefined."""
    value = spearman(a, b)
    return None if math.isnan(value) else value


def compare(
    selected: list[dict], entries: list[dict], ks: tuple[int, ...] = KS, min_documents: int = MIN_DOCUMENTS
) -> dict:
    """Return rho, top-k overlap and the shared-vocabulary rows for one explanation file."""
    chi2 = selected_chi2(selected)
    attributions = word_attributions(entries)
    shared = sorted(w for w in chi2 if w in attributions and attributions[w][1] >= min_documents)
    chi = {w: chi2[w] for w in shared}
    attribution = {w: attributions[w][0] for w in shared}
    chi_rank = {w: i for i, w in enumerate(ranking(chi), start=1)}
    attribution_rank = {w: i for i, w in enumerate(ranking(attribution), start=1)}
    return {
        "n_documents": len(entries),
        "n_selected_terms": len(chi2),
        "shared_vocabulary_size": len(shared),
        "spearman": rho([chi[w] for w in shared], [attribution[w] for w in shared]),
        "top_k": [topk_overlap(chi, attribution, k) for k in ks],
        "words": [
            {
                "term": w,
                "chi2": chi[w],
                "chi2_rank": chi_rank[w],
                "mean_abs_attribution": attribution[w],
                "attribution_rank": attribution_rank[w],
                "documents": attributions[w][1],
            }
            for w in ranking(chi)
        ],
    }


def validity_check(
    selected: list[dict], vocabulary_chi2: dict[str, float], coefficients: dict[str, float], positive_label: int = 1
) -> dict:
    """Return rho between chi-square and |E2 coefficient|, the sign agreement and whether the floor was met."""
    everywhere = sorted(set(vocabulary_chi2) & set(coefficients))
    known = [row for row in selected if row["term"] in coefficients]
    agree = sum((coefficients[r["term"]] > 0) == (r["label"] == positive_label) for r in known)
    whole = rho([vocabulary_chi2[w] for w in everywhere], [abs(coefficients[w]) for w in everywhere])
    return {
        "whole_vocabulary": {"n_terms": len(everywhere), "spearman": whole},
        "selected_terms": {
            "n_terms": len(known),
            "n_not_in_e2_vocabulary": len(selected) - len(known),
            "spearman": rho([r["chi2"] for r in known], [abs(coefficients[r["term"]]) for r in known]),
            "sign_agreement": agree / len(known) if known else None,
        },
        "floor": MIN_VALIDITY_RHO,
        "passed": whole is not None and whole >= MIN_VALIDITY_RHO,
    }


def e2_coefficients(pipeline) -> dict[str, float]:
    """Return unigram -> coefficient of the engineered pipeline."""
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    return {str(n): float(c) for n, c in zip(names, pipeline.named_steps["clf"].coef_[0]) if " " not in n}


def run_validity_check(selected: list[dict]) -> dict:
    """Return the validity check against the saved E2 model, with chi-square refitted on train only."""
    texts, labels = select.load_training("sentiment")
    statistics = select.class_statistics(texts, labels, sorted(config.LABELS))
    whole = dict(zip(statistics["terms"], (float(v) for v in statistics["chi2"][1])))  # same for both classes
    pipeline = joblib.load(config.MODELS_DIR / f"{LINEAR_MODEL}.joblib")
    return validity_check(selected, whole, e2_coefficients(pipeline))


def rank_figure(result: dict, path: Path, title: str) -> Path:
    """Return the path of a scatter of chi-square rank against attribution rank, one point per word."""
    figure = Figure(figsize=(7, 7))
    axis = figure.subplots()
    x = [row["chi2_rank"] for row in result["words"]]
    y = [row["attribution_rank"] for row in result["words"]]
    axis.scatter(x, y, s=12)
    for row in result["words"]:
        axis.annotate(row["term"], (row["chi2_rank"], row["attribution_rank"]), fontsize=6)
    axis.set_xlabel("chi-square rank (1 = highest)")
    axis.set_ylabel("mean absolute attribution rank (1 = highest)")
    axis.set_title(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path


def main() -> None:
    """Return nothing; write results/rq4_overlap_<dataset>.json, its figure and the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(config.DATASETS), default="sentiment")
    parser.add_argument("--sample", type=int, help="use the N-document sample files instead of the E6 files")
    parser.add_argument("--min-documents", type=int, default=MIN_DOCUMENTS)
    args = parser.parse_args()
    start = time.perf_counter()
    config.set_seeds()
    chi2_path = config.RESULTS_DIR / f"chi2_selected_{args.dataset}.json"
    paths = source_paths(args.dataset, args.sample)
    run = {
        "dataset": args.dataset,
        "seed": config.SEED,
        "chi2_file": chi2_path.relative_to(config.ROOT).as_posix(),
        "sources": {method: p.relative_to(config.ROOT).as_posix() for method, p in paths.items()},
        "headline": HEADLINE,
        "entries_used": "original version only",
        "min_documents": args.min_documents,
        "ks": list(KS),
        "chance": "k / shared vocabulary size",
        "min_validity_rho": MIN_VALIDITY_RHO,
    }
    print("config:", run)
    selected = json.loads(chi2_path.read_text(encoding="utf-8"))["terms"]
    methods = {m: compare(selected, load_entries(p), KS, args.min_documents) for m, p in paths.items()}
    if args.dataset == "sentiment":
        validity = run_validity_check(selected)
    else:
        validity = {"skipped": f"no engineered pipeline is trained on {args.dataset}"}
    content = {**run, "validity_check": validity, "methods": methods}
    figure_path = rank_figure(
        methods[HEADLINE],
        config.RESULTS_DIR / "figures" / f"rq4_overlap_{args.dataset}.png",
        f"{args.dataset}: chi-square vs Integrated Gradients, {methods[HEADLINE]['n_documents']} documents",
    )
    json_path = data.write_json(content, f"rq4_overlap_{args.dataset}.json")
    for method, result in methods.items():
        print(f"{method}: shared vocabulary {result['shared_vocabulary_size']}, "
              f"spearman {result['spearman']}, top-k {result['top_k']}")
    print("validity check:", validity)
    if validity.get("passed") is False:
        print("\n*** WARNING: chi-square and E2's coefficients do NOT agree. Do not report F2 until this "
              "is understood: it points to a fault, not a finding. ***\n")
    run["shared_vocabulary_size"] = {m: r["shared_vocabulary_size"] for m, r in methods.items()}
    run["validity_passed"] = validity.get("passed")
    run["outputs"] = [p.relative_to(config.ROOT).as_posix() for p in (json_path, figure_path)]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, f"rq4_overlap_run_log_{args.dataset}.json")


if __name__ == "__main__":
    main()
