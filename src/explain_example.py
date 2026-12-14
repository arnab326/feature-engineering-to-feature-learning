"""The demo's invented-word example: both models explained on one fixed review containing a made-up word.

The text is written here, not drawn from the dataset, so no test data is touched. E2 gets its exact
per-word contributions and E3 Integrated Gradients (n_steps 50, [PAD] baseline), the same methods
as E6. Two facts are looked up, not computed: whether the invented word is a feature of the fitted
TF-IDF vectoriser (it must not be, or the example shows nothing), and which subwords DistilBERT's
tokeniser splits it into. Writes results/explanations/invented_word.json.
"""

import argparse
import time

import joblib
import torch

from src import config, data
from src.explain_linear import EXPLANATIONS_DIR, _parts, word_spans
from src.explain_linear import explain_document as explain_linear
from src.explain_transformer import N_STEPS, load_model
from src.explain_transformer import explain_document as explain_ig

TEXT = "The acting was superb, but the ending felt utterly snorfled."
WORD = "snorfled"  # invented: checked below to be absent from the TF-IDF vocabulary
MODELS = ("linear_bigram", "distilbert")  # E2 and E3 at the main seed
OUTPUT = f"{EXPLANATIONS_DIR}/invented_word.json"


def word_positions(text: str, word: str) -> list[int]:
    """Return the positions of word among text's \\w+ words; raise if it does not occur."""
    positions = [i for i, (s, e) in enumerate(word_spans(text)) if text[s:e] == word]
    if not positions:
        raise ValueError(f"{word!r} is not a word of the example text")
    return positions


def tfidf_features_with(pipeline, text: str, word: str) -> list[str]:
    """Return the vectoriser's features in text that contain word; raise if word itself is a feature."""
    vectoriser, _ = _parts(pipeline)
    analysed = vectoriser.build_analyzer()(text)
    token = vectoriser.build_analyzer()(word)
    if any(t in vectoriser.vocabulary_ for t in token):
        raise ValueError(f"{word!r} is in the TF-IDF vocabulary, so it is not an unseen word")
    return sorted({f for f in analysed if f in vectoriser.vocabulary_ and set(token) & set(f.split())})


def explain_example(pipeline, model, tokenizer, text: str = TEXT, word: str = WORD) -> dict:
    """Return the example text, the invented word's lookups and both models' explanations."""
    return {
        "text": text,
        "word": word,
        "word_positions": word_positions(text, word),
        "tfidf_features_containing_word": tfidf_features_with(pipeline, text, word),
        "distilbert_subwords": tokenizer.tokenize(word),
        "explanations": {
            "linear_bigram": explain_linear(pipeline, text, "linear_bigram"),
            "distilbert": explain_ig(model, tokenizer, text, "pad", N_STEPS, "distilbert"),
        },
    }


def main() -> None:
    """Return nothing; explain the invented-word example with E2 and E3 and write it with a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.perf_counter()
    config.set_seeds(config.SEED)
    torch.use_deterministic_algorithms(True)
    run = {"seed": config.SEED, "models": list(MODELS), "text": TEXT, "word": WORD,
           "methods": {"linear_bigram": "exact contributions", "distilbert": f"Integrated Gradients, pad baseline, n_steps {N_STEPS}"},
           "device": "cpu", "data_used": "none: the text is fixed in src/explain_example.py"}
    print("config:", run)
    pipeline = joblib.load(config.MODELS_DIR / "linear_bigram.joblib")
    model, tokenizer = load_model(config.MODELS_DIR / "distilbert")
    result = explain_example(pipeline, model, tokenizer)
    path = data.write_json(result, OUTPUT)
    for name, explanation in result["explanations"].items():
        scores = dict(zip(explanation["tokens"], explanation["scores"]))
        print(f"{name}: predicted {config.LABELS[explanation['predicted']]} ({explanation['proba']:.4f}), {WORD} scored {scores[WORD]}")
    print("TF-IDF features containing the word:", result["tfidf_features_containing_word"])
    print("DistilBERT subwords:", result["distilbert_subwords"])
    run["outputs"] = [path.relative_to(config.ROOT).as_posix()]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")
    data.write_json(run, "explain_example_run_log.json")


if __name__ == "__main__":
    main()
