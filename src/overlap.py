"""E7: how much of each explanation's top-k lands on the words a human edited to flip the label.

Edit spans are the positions in the original review that the human replaced or deleted, found by
difflib.SequenceMatcher over the shared \\w+ words (explain_linear.word_spans), so positions line
up with the explanation files. Edit-Overlap@k = |top-k words and edit spans in common| / min(k, |spans|).
Top-k are the k highest scores toward the predicted class, ties broken by position. Words a model
did not score (DistilBERT past its token limit) are left out of both the top-k and the spans, and
the chance baseline is computed over the same eligible words, so the two numbers are comparable.
Only the original version of each E6 document is used: its spans are the human's edits to it.
"""

import argparse
import difflib
import json
import random
import time
from pathlib import Path

import pandas as pd

from src import config, data
from src.explain_linear import EXPLANATIONS_DIR, word_spans

KS = (5, 10)
N_DRAWS = 1000  # random draws used to cross-check the analytic chance baseline
SOURCES = (  # (model, attribution method, E6 explanation file under results/)
    ("linear_bigram", "contribution", f"{EXPLANATIONS_DIR}/e6_linear_bigram.json"),
    ("distilbert", "integrated_gradients", f"{EXPLANATIONS_DIR}/e6_ig_distilbert_pad_steps50.json"),
    ("linear_bigram", "occlusion", f"{EXPLANATIONS_DIR}/e6_occlusion_linear_bigram.json"),
    ("distilbert", "occlusion", f"{EXPLANATIONS_DIR}/e6_occlusion_distilbert.json"),
)
OUTPUT = "overlap.csv"
COLUMNS = ["doc_id", "model", "method", "k", "overlap", "chance", "n_words", "n_spans"]


def words(text: str) -> list[str]:
    """Return the \\w+ words of text, in order."""
    return [text[start:end] for start, end in word_spans(text)]


def edit_spans(original: list[str], revised: list[str]) -> list[int]:
    """Return the positions in original that the revision replaced or deleted."""
    matcher = difflib.SequenceMatcher(a=original, b=revised, autojunk=False)  # autojunk would skip common words
    return [i for tag, i1, i2, _, _ in matcher.get_opcodes() if tag in ("replace", "delete") for i in range(i1, i2)]


def eligible(scores: list[float | None]) -> list[int]:
    """Return the positions that have a score."""
    return [i for i, score in enumerate(scores) if score is not None]


def top_k(scores: list[float | None], k: int) -> list[int]:
    """Return the positions of the k highest scores, ties broken by earlier position; None never ranks."""
    return sorted(eligible(scores), key=lambda i: (-scores[i], i))[:k]


def edit_overlap_at_k(scores: list[float | None], spans: list[int], k: int) -> float | None:
    """Return Edit-Overlap@k over scored words, or None if no edited word was scored."""
    scored_spans = set(spans) & set(eligible(scores))
    if not scored_spans:
        return None
    return len(set(top_k(scores, k)) & scored_spans) / min(k, len(scored_spans))


def chance_baseline(n_words: int, n_spans: int, k: int) -> float:
    """Return the expected Edit-Overlap@k when the top-k are k words drawn uniformly without replacement."""
    if not 0 < n_spans <= n_words:
        raise ValueError(f"need 0 < n_spans <= n_words, got {n_spans} and {n_words}")
    drawn = min(k, n_words)
    return drawn * n_spans / n_words / min(k, n_spans)  # hypergeometric mean of the hits, over the denominator


def sampled_chance(n_words: int, n_spans: int, k: int, draws: int = N_DRAWS, seed: int = config.SEED) -> float:
    """Return the mean Edit-Overlap@k of `draws` random top-k sets, spans being the first n_spans positions."""
    rng = random.Random(seed)
    drawn = min(k, n_words)
    hits = sum(sum(1 for i in rng.sample(range(n_words), drawn) if i < n_spans) for _ in range(draws))
    return hits / draws / min(k, n_spans)


def document_rows(document: dict, entry: dict, model: str, method: str, ks: tuple[int, ...] = KS) -> list[dict]:
    """Return one row per k for one document's original version and one explanation of it."""
    original = words(document["original"])
    if entry["tokens"] != original:
        raise ValueError(f"id {document['id']}: explanation words differ from the document's words")
    scores = entry["scores"]
    scored = set(eligible(scores))
    spans = [i for i in edit_spans(original, words(document["revised"])) if i in scored]
    rows = []
    for k in ks:
        overlap = edit_overlap_at_k(scores, spans, k)
        chance = chance_baseline(len(scored), len(spans), k) if spans else None
        rows.append(dict(zip(COLUMNS, [document["id"], model, method, k, overlap, chance, len(scored), len(spans)])))
    return rows


def load_entries(path: Path) -> dict[int, dict]:
    """Return the original-version explanations in one E6 file, by document id."""
    entries = json.loads(path.read_text(encoding="utf-8"))["documents"]
    return {e["id"]: e for e in entries if e["version"] == "original"}


def overlap_table(documents: list[dict], results_dir: Path = config.RESULTS_DIR) -> pd.DataFrame:
    """Return Edit-Overlap@k and its chance baseline for every document, source and k."""
    rows = []
    for model, method, name in SOURCES:
        entries = load_entries(results_dir / name)
        if set(entries) != {d["id"] for d in documents}:
            raise ValueError(f"{name}: ids differ from the selection")
        rows += [row for d in documents for row in document_rows(d, entries[d["id"]], model, method)]
    return pd.DataFrame(rows, columns=COLUMNS)


def chance_check(table: pd.DataFrame) -> float:
    """Return the largest gap between the analytic chance baseline and N_DRAWS random draws."""
    cases = table.dropna(subset=["chance"]).drop_duplicates(["n_words", "n_spans", "k"])
    return max(abs(r.chance - sampled_chance(r.n_words, r.n_spans, r.k)) for r in cases.itertuples())


def main() -> None:
    """Return nothing; write results/overlap.csv for the 20 E6 documents and a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.perf_counter()
    documents = data.load_selection()
    run = {
        "seed": config.SEED,
        "ks": list(KS),
        "documents": f"results/{data.SELECTION_FILE}: {len(documents)} ids, original version",
        "sources": [{"model": m, "method": t, "file": f"results/{f}"} for m, t, f in SOURCES],
        "ranking": "highest score toward the predicted class, ties by position; unscored words excluded",
        "chance": f"analytic hypergeometric mean, cross-checked with {N_DRAWS} draws at the seed",
    }
    print("config:", run)
    table = overlap_table(documents)
    path = config.RESULTS_DIR / OUTPUT
    table.to_csv(path, index=False, lineterminator="\n")
    means = table.groupby(["model", "method", "k"], sort=False)[["overlap", "chance"]].mean()
    print(means.to_string())
    run["rows"] = len(table)
    run["documents_without_scored_spans"] = sorted(set(table.loc[table["overlap"].isna(), "doc_id"]))
    run["max_gap_analytic_vs_sampled"] = chance_check(table)
    run["outputs"] = [path.relative_to(config.ROOT).as_posix()]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, "overlap_run_log.json")


if __name__ == "__main__":
    main()
