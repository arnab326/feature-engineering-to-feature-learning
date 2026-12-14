"""Explanations for the engineered pipeline (E2): global coefficients and exact per-word contributions.

For logistic regression the decision value is exactly intercept + sum over features of
tf-idf value x coefficient, so a document's explanation can be made to add up to the model's
output. Each feature's contribution is split equally over its occurrences, and an n-gram's share
of one occurrence is split equally over its n words; splitting never changes the total.
"""

import argparse
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from src import config, data

MODEL = "linear_bigram"  # E2 at the main seed
TOP_N = 25
WORD = re.compile(r"\w+")  # the word definition shared by every explanation module
EXPLANATIONS_DIR = "explanations"
VERSIONS = (("original", "label"), ("revised", "revised_label"))  # text key, true-label key in e6_documents.json
E6_SOURCE = "results/e6_documents.json: 20 test ids, original and revised text"


def word_spans(text: str) -> list[tuple[int, int]]:
    """Return the (start, end) character span of every word in text, in order."""
    return [match.span() for match in WORD.finditer(text)]


def _parts(pipeline: Pipeline):
    """Return (vectoriser, classifier), after checking the classes are 0 and 1."""
    vectoriser, classifier = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    if list(classifier.classes_) != sorted(config.LABELS):
        raise ValueError(f"classifier classes {classifier.classes_} are not {sorted(config.LABELS)}")
    return vectoriser, classifier


def global_top_features(pipeline: Pipeline, n: int = TOP_N) -> dict:
    """Return the n most positive and n most negative coefficients, with the intercept."""
    vectoriser, classifier = _parts(pipeline)
    names = vectoriser.get_feature_names_out()
    coefficients = classifier.coef_[0]
    order = np.lexsort((names, -coefficients))  # descending coefficient, ties by name
    rows = [{"feature": str(names[i]), "coefficient": float(coefficients[i])} for i in order]
    return {
        "direction": f"positive coefficients push towards {config.LABELS[1]}",
        "n": n,
        "intercept": float(classifier.intercept_[0]),
        "positive": rows[:n],
        "negative": rows[::-1][:n],
    }


def global_figure(top: dict, path: Path, title: str) -> Path:
    """Return the path of a horizontal bar chart of the top positive and negative coefficients."""
    rows = top["negative"][::-1] + top["positive"][::-1]  # most negative at the bottom
    values = [row["coefficient"] for row in rows]
    figure = Figure(figsize=(6, 0.22 * len(rows) + 1))
    axis = figure.subplots()
    axis.barh(range(len(rows)), values, color=["tab:blue" if v > 0 else "tab:red" for v in values])
    axis.set_yticks(range(len(rows)), [row["feature"] for row in rows], fontsize=8)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel(f"coefficient (positive pushes towards {config.LABELS[1]})")
    axis.set_title(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path


def _token_positions(vectoriser, text: str, spans: list[tuple[int, int]]) -> tuple[list[str], list[int]]:
    """Return (the vectoriser's tokens, the word index each came from), checked against its tokeniser."""
    preprocess, tokenize = vectoriser.build_preprocessor(), vectoriser.build_tokenizer()
    tokens, owners = [], []
    for index, (start, end) in enumerate(spans):
        for token in tokenize(preprocess(text[start:end])):
            tokens.append(token)
            owners.append(index)
    if tokens != tokenize(preprocess(text)):
        raise ValueError("vectoriser tokens do not line up with word spans")
    return tokens, owners


def _ngrams(vectoriser, tokens: list[str], owners: list[int]) -> list[tuple[str, list[int]]]:
    """Return every n-gram with the word indices it covers, checked against the vectoriser's analyser."""
    low, high = vectoriser.ngram_range
    grams = [
        (" ".join(tokens[i : i + n]), owners[i : i + n])
        for n in range(low, high + 1)
        for i in range(len(tokens) - n + 1)
    ]
    if Counter(g for g, _ in grams) != Counter(vectoriser.build_analyzer()(" ".join(tokens))):
        raise ValueError("vectoriser settings are not supported: n-grams do not match its analyser")
    return grams


def explain_document(pipeline: Pipeline, text: str, model: str = MODEL) -> dict:
    """Return per-word contributions towards the predicted class; with the intercept they sum to its decision value."""
    vectoriser, classifier = _parts(pipeline)
    spans = word_spans(text)
    grams = _ngrams(vectoriser, *_token_positions(vectoriser, text, spans))
    row = vectoriser.transform([text])
    contribution = {int(i): float(v) * float(classifier.coef_[0][i]) for i, v in zip(row.indices, row.data)}
    present = [(vectoriser.vocabulary_[g], owners) for g, owners in grams if g in vectoriser.vocabulary_]
    occurrences = Counter(index for index, _ in present)
    toward_positive = [0.0] * len(spans)
    for index, owners in present:
        share = contribution[index] / occurrences[index] / len(owners)
        for owner in owners:
            toward_positive[owner] += share
    decision = float(classifier.decision_function(row)[0])
    predicted = int(classifier.predict(row)[0])
    sign = 1.0 if predicted == 1 else -1.0
    intercept = float(classifier.intercept_[0])
    return {
        "tokens": [text[start:end] for start, end in spans],
        "scores": [sign * score + 0.0 for score in toward_positive],  # + 0.0 turns -0.0 into 0.0
        "predicted": predicted,
        "proba": float(classifier.predict_proba(row)[0][predicted]),
        "meta": {
            "method": "tfidf_x_coefficient",
            "model": model,
            "sign": "toward_predicted",
            "units": "log-odds",
            "spans": [list(span) for span in spans],
            "intercept_toward_predicted": sign * intercept,
            "decision_toward_predicted": sign * decision,
            "intercept": intercept,
            "decision_function": decision,
            "n_features_present": len(contribution),
        },
    }


def explain_selection(explain: Callable[[str], dict], documents: list[dict]) -> list[dict]:
    """Return one explanation per document and version, tagged with its id, version and true label."""
    return [
        {"id": doc["id"], "version": version, "label": doc[label_key], **explain(doc[version])}
        for doc in documents
        for version, label_key in VERSIONS
    ]


def write_selection_explanations(entries: list[dict], name: str) -> Path:
    """Return the path of E6 explanations written under results/explanations/."""
    content = {"source": E6_SOURCE, "ids": sorted({e["id"] for e in entries}), "documents": entries}
    return data.write_json(content, f"{EXPLANATIONS_DIR}/{name}.json")


def main() -> None:
    """Return nothing; write the E2 global coefficient table, its figure and the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--top", type=int, default=TOP_N)
    parser.add_argument("--e6", action="store_true", help="also explain the 20 E6 test documents (touches the test set)")
    args = parser.parse_args()
    start = time.perf_counter()
    model_path = config.MODELS_DIR / f"{args.model}.joblib"
    pipeline = joblib.load(model_path)
    run = {
        "model": args.model,
        "model_path": model_path.relative_to(config.ROOT).as_posix(),
        "seed": int(pipeline.named_steps["clf"].random_state),
        "top_n": args.top,
        "n_features": len(pipeline.named_steps["tfidf"].vocabulary_),
        "data_used": E6_SOURCE if args.e6 else "none: coefficients only",
    }
    print("config:", run)
    top = global_top_features(pipeline, args.top)
    name = f"{args.model}_global_top{args.top}"
    json_path = data.write_json(top, f"{EXPLANATIONS_DIR}/{name}.json")
    figure_path = global_figure(top, config.RESULTS_DIR / "figures" / f"{name}.png", f"{args.model}: top {args.top} coefficients each way")
    paths = [json_path, figure_path]
    if args.e6:
        entries = explain_selection(lambda text: explain_document(pipeline, text, args.model), data.load_selection())
        paths.append(write_selection_explanations(entries, f"e6_{args.model}"))
    run["outputs"] = [p.relative_to(config.ROOT).as_posix() for p in paths]
    print("wrote:", *run["outputs"], f"in {time.perf_counter() - start:.1f}s")
    data.write_json(run, f"explain_linear{'_e6' if args.e6 else ''}_run_log.json")


if __name__ == "__main__":
    main()
