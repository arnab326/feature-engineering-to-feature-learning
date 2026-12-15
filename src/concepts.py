"""F8, F9: what each class concept of an SAE does, and how its words compare with the chi-square words.

For the SAEs of src/sae.py, on one split of AG News. The class concepts are latents 0-19 of a
ClassifSAE (the ones its classification loss read) and, for the TopK baseline, which has none
designated, the 20 latents with the largest total activation on train (our rule). A concept is
active in a document when its activation is above zero. Dead concepts are reported with empty
metrics and never replaced.

- RAcc (after Le Bail et al., 2026): the model's own classification layer on a reconstruction from
  the 20 concepts only. Agreement with the model's prediction (majority class as baseline) and
  accuracy on the gold labels (full-model accuracy as baseline). One value per SAE.
- Conditional flip rate: among the documents where the concept is active, the share whose predicted
  label changes when it is zeroed in the full reconstruction. Baseline: zeroing another active
  latent drawn at random (SEED) in the same documents.
- ConceptSim: mean pairwise cosine similarity of MiniLM embeddings of the activating documents. The
  metric is from Le Bail et al. (2026), Eq. 5, not ours; they pick activating documents by a
  one-dimensional clustering of activations, we take every activation above zero. Baseline: random
  document sets of the same size.
- Enriched words: the 10 words with the highest smoothed log-odds of appearing in an activating
  document rather than another one.
- F9: the share of those words in the chi-square top 50 of the concept's dominant class (the class
  the model predicts most often among its activating documents). Baselines: 50 / vocabulary size,
  and the same share against the other classes' chi-square words.

The smoothing, the minimum document count of an enriched word, the number of random draws and the
dominant-class rule are our choices. Concept names are not assigned here.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer

from src import config, data, sae
from src.explain_linear import WORD

DATASET = "ag_news"
RUNS = ("classifsae_lambda1", "classifsae_lambda0.1", "classifsae_lambda10", "topk")
MAIN_RUN = "classifsae_lambda1"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_MAX_LENGTH = 256
TOP_WORDS = 10
MIN_WORD_DOCUMENTS = 3
SMOOTHING = 0.5
RANDOM_SETS = 20
EXAMPLES = 5


def class_latents(model_name: str, train_z: torch.Tensor, count: int = sae.N_CLASS_LATENTS) -> list[int]:
    """Return the ids of the concepts to describe: the first 20, or for TopK the 20 most active on train."""
    if model_name != "topk":
        return list(range(count))
    totals = train_z.sum(dim=0)
    return sorted(range(train_z.shape[1]), key=lambda j: (-float(totals[j]), j))[:count]


@torch.no_grad()
def codes(model: sae.TopKSAE, h: torch.Tensor) -> torch.Tensor:
    """Return z of every vector."""
    return torch.cat([model.sparse_code(model.pre_activations(chunk)) for chunk in h.split(sae.EVAL_CHUNK)])


@torch.no_grad()
def predictions(model: sae.TopKSAE, z: torch.Tensor, head, scale: float) -> np.ndarray:
    """Return the classification layer's label for the reconstruction of each row of z."""
    labels = [head(model.decode(chunk) / scale).argmax(dim=1) for chunk in z.split(sae.EVAL_CHUNK)]
    return torch.cat(labels).numpy()


def classification_head(model):
    """Return the function from unscaled [CLS] vectors to logits that the fine-tuned DistilBERT applies."""

    def head(cls: torch.Tensor) -> torch.Tensor:
        """Return the logits of each vector."""
        return model.classifier(torch.relu(model.pre_classifier(cls)))

    return head


def racc(model: sae.TopKSAE, z: torch.Tensor, latents: list[int], head, scale: float,
         predicted: np.ndarray, gold: np.ndarray) -> dict:
    """Return agreement and accuracy of the reconstruction from the chosen concepts only, with baselines."""
    only = torch.zeros_like(z)
    only[:, latents] = z[:, latents]
    labels = predictions(model, only, head, scale)
    return {
        "agreement_with_model": float((labels == predicted).mean()),
        "agreement_with_model_baseline_majority": float(np.bincount(predicted).max() / len(predicted)),
        "accuracy": float((labels == gold).mean()),
        "accuracy_baseline_full_model": float((predicted == gold).mean()),
    }


def other_active_latent(row: np.ndarray, concept: int, rng: np.random.Generator) -> int | None:
    """Return one active latent of a document other than the concept, at random, or None."""
    choices = np.flatnonzero(row > 0)
    choices = choices[choices != concept]
    return int(rng.choice(choices)) if len(choices) else None


def flip_rate(model: sae.TopKSAE, z: torch.Tensor, concept: int, head, scale: float,
              base: np.ndarray, rng: np.random.Generator) -> dict:
    """Return the share of activating documents whose label flips without the concept, and the random baseline."""
    active = torch.nonzero(z[:, concept] > 0).ravel()
    result = {"flip_rate": None, "flip_rate_baseline_random_latent": None,
              "n_flipped": 0, "n_baseline_documents": 0}
    if not len(active):
        return result
    without = z[active].clone()
    without[:, concept] = 0
    flipped = predictions(model, without, head, scale) != base[active.numpy()]
    result["flip_rate"] = float(flipped.mean())
    result["n_flipped"] = int(flipped.sum())
    rows = z[active].numpy()
    drawn = [other_active_latent(row, concept, rng) for row in rows]
    keep = [i for i, latent in enumerate(drawn) if latent is not None]
    if keep:
        control = z[active[keep]].clone()
        control[torch.arange(len(keep)), torch.tensor([drawn[i] for i in keep])] = 0
        changed = predictions(model, control, head, scale) != base[active[keep].numpy()]
        result["flip_rate_baseline_random_latent"] = float(changed.mean())
        result["n_baseline_documents"] = len(keep)
    return result


def mean_pairwise_cosine(unit: np.ndarray) -> float | None:
    """Return the mean cosine similarity over all pairs of unit-length rows, or None for fewer than two."""
    n = len(unit)
    if n < 2:
        return None
    total = unit.sum(axis=0, dtype=np.float64)
    return float((total @ total - (unit.astype(np.float64) ** 2).sum()) / (n * (n - 1)))


def concept_sim(embeddings: np.ndarray, active: np.ndarray, rng: np.random.Generator) -> dict:
    """Return ConceptSim of the activating documents and the mean over random sets of the same size."""
    value = mean_pairwise_cosine(embeddings[active])
    if value is None:
        return {"concept_sim": None, "concept_sim_baseline_random_documents": None}
    draws = [mean_pairwise_cosine(embeddings[rng.choice(len(embeddings), len(active), replace=False)])
             for _ in range(RANDOM_SETS)]
    return {"concept_sim": value, "concept_sim_baseline_random_documents": float(np.mean(draws))}


@torch.no_grad()
def embed(model, tokenizer, texts: list[str], batch_size: int) -> np.ndarray:
    """Return each text's mean-pooled, unit-length embedding, in order."""
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start : start + batch_size], truncation=True, max_length=ENCODER_MAX_LENGTH,
                          padding=True, return_tensors="pt")
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        rows.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
    return np.concatenate(rows)


def load_encoder():
    """Return the (model, tokeniser) of the pinned MiniLM sentence encoder."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
    return AutoModel.from_pretrained(ENCODER, revision=ENCODER_REVISION).eval(), tokenizer


def word_presence(texts: list[str]) -> tuple[np.ndarray, object]:
    """Return (the words, documents-by-words binary matrix) over these texts."""
    vectoriser = CountVectorizer(binary=True, token_pattern=WORD.pattern)
    matrix = vectoriser.fit_transform(texts)
    return vectoriser.get_feature_names_out(), matrix


def enriched_words(words: np.ndarray, matrix, active: np.ndarray, top: int = TOP_WORDS,
                   min_documents: int = MIN_WORD_DOCUMENTS) -> list[dict]:
    """Return the words with the highest smoothed log-odds in the activating documents, ties by word."""
    n, n_active = matrix.shape[0], len(active)
    if not 0 < n_active < n:
        return []
    inside = np.asarray(matrix[active].sum(axis=0)).ravel().astype(float)
    outside = np.asarray(matrix.sum(axis=0)).ravel() - inside
    odds = np.log((inside + SMOOTHING) / (n_active - inside + SMOOTHING)) - np.log(
        (outside + SMOOTHING) / (n - n_active - outside + SMOOTHING))
    candidates = np.flatnonzero((inside >= min_documents) & (odds > 0))
    ranked = sorted(candidates, key=lambda j: (-odds[j], words[j]))[:top]
    return [{"word": str(words[j]), "log_odds": float(odds[j]), "active_documents": int(inside[j]),
             "other_documents": int(outside[j])} for j in ranked]


def chi_square_overlap(words: list[str], dominant: int, chi2: dict[int, set[str]], vocabulary_size: int,
                       top_per_class: int) -> dict:
    """Return the F9 share for the dominant class, with the chance level and the other classes' share."""
    result = {"chi2_overlap": None, "chi2_overlap_baseline_chance": top_per_class / vocabulary_size,
              "chi2_overlap_baseline_other_classes": None}
    if words:
        share = {label: sum(word in terms for word in words) / len(words) for label, terms in chi2.items()}
        result["chi2_overlap"] = share[dominant]
        result["chi2_overlap_baseline_other_classes"] = float(
            np.mean([value for label, value in share.items() if label != dominant]))
    return result


def top_examples(activation: np.ndarray, texts: list[str], ids: list[int], predicted: np.ndarray,
                 gold: np.ndarray, count: int = EXAMPLES) -> list[dict]:
    """Return the documents with the largest activations, ties by position."""
    ranked = sorted(np.flatnonzero(activation > 0), key=lambda i: (-activation[i], i))[:count]
    return [{"id": ids[i], "activation": float(activation[i]), "predicted": int(predicted[i]),
             "gold": int(gold[i]), "text": texts[i]} for i in ranked]


def describe_concept(concept: int, context: dict, rng: np.random.Generator) -> dict:
    """Return one concept's record: class, words, examples and every metric with its baseline."""
    z, labels = context["z"], config.dataset_config(DATASET).labels
    activation = z[:, concept].numpy()
    active = np.flatnonzero(activation > 0)
    record = {"id": concept, "n_active": len(active), "dominant_class": None}
    record.update(flip_rate(context["sae"], z, concept, context["head"], context["scale"], context["base"], rng))
    record.update(concept_sim(context["embeddings"], active, rng))
    words = enriched_words(*context["presence"], active, min_documents=context["min_word_documents"])
    record["enriched_words"] = words
    dominant = int(np.bincount(context["predicted"][active]).argmax()) if len(active) else 0
    overlap = chi_square_overlap([w["word"] for w in words], dominant, *context["chi2"])
    record.update(overlap)
    if len(active):
        record["dominant_class"] = labels[dominant]
        record["dominant_class_share"] = float((context["predicted"][active] == dominant).mean())
    record["examples"] = top_examples(activation, context["texts"], context["ids"], context["predicted"], context["gold"])
    return record


METRICS = ("flip_rate", "flip_rate_baseline_random_latent", "concept_sim",
           "concept_sim_baseline_random_documents", "chi2_overlap", "chi2_overlap_baseline_chance",
           "chi2_overlap_baseline_other_classes")


def summarise(concepts: list[dict]) -> dict:
    """Return the unweighted mean of each metric and baseline over the concepts where both exist."""
    summary = {"n_concepts": len(concepts), "n_never_active": sum(c["n_active"] == 0 for c in concepts)}
    for name in METRICS:
        values = [c[name] for c in concepts if c[name] is not None and c["n_active"] > 0]
        summary[name] = float(np.mean(values)) if values else None
        summary[f"{name}_n"] = len(values)
    return summary


def sae_path(name: str) -> Path:
    """Return the saved weights of one run."""
    return config.dataset_config(DATASET).models_dir / "sae" / f"{name}.pt"


def load_sae(name: str) -> tuple[sae.TopKSAE, float, dict]:
    """Return (autoencoder, scale factor, settings) of a saved run."""
    stored = torch.load(sae_path(name), weights_only=True)
    settings, state = stored["settings"], stored["state_dict"]
    n_classes = len(config.dataset_config(DATASET).labels)
    model = sae.TopKSAE(state["b_dec"].shape[0], settings["m"], settings["k"], n_classes)
    model.load_state_dict(state)
    return model.eval(), float(stored["scale"]), settings


def load_vectors(split: str, limit: int | None) -> dict:
    """Return one split's cached vectors with its texts and gold labels, after checking the ids match."""
    path = sae.cache_path(DATASET, split, None)
    if not path.is_file():
        raise FileNotFoundError(f"no cached vectors at {path}; run src.sae first")
    stored = np.load(path)
    texts, gold, ids = data.load_dataset_split(DATASET, split)
    if stored["ids"].tolist() != ids:
        raise ValueError(f"the cached {split} vectors are not these documents")
    return {"h": torch.from_numpy(stored["h"][:limit]), "predicted": stored["predicted"][:limit],
            "scale": float(stored["scale"]), "texts": texts[:limit], "ids": ids[:limit],
            "gold": np.array(gold[:limit])}


def load_chi_square() -> tuple[dict[int, set[str]], int, int]:
    """Return (label -> its chi-square terms, vocabulary size, terms per class) from F1's AG News file."""
    content = json.loads((config.RESULTS_DIR / f"chi2_selected_{DATASET}.json").read_text(encoding="utf-8"))
    terms: dict[int, set[str]] = {}
    for row in content["terms"]:
        terms.setdefault(row["label"], set()).add(row["term"])
    return terms, content["vocabulary_size"], content["top_per_class"]


def describe_run(name: str, split: dict, train_h: torch.Tensor, shared: dict, seed: int) -> dict:
    """Return the record of one SAE: its RAcc, its 20 concepts and their means."""
    model, scale, settings = load_sae(name)
    if not np.isclose(scale, split["scale"]):
        raise ValueError(f"{name} was trained with another scale factor than the cached vectors")
    z = codes(model, split["h"])
    latents = class_latents(settings["model"], codes(model, train_h))
    context = {**shared, **split, "sae": model, "scale": scale, "z": z,
               "base": predictions(model, z, shared["head"], scale)}
    rng = np.random.default_rng(seed)
    concepts = [describe_concept(j, context, rng) for j in latents]
    return {
        "name": name,
        "main": name == MAIN_RUN,
        "settings": settings,
        "concept_ids": latents,
        "racc": racc(model, z, latents, shared["head"], scale, split["predicted"], split["gold"]),
        "full_reconstruction_agreement": float((context["base"] == split["predicted"]).mean()),
        "summary": summarise(concepts),
        "concepts": concepts,
    }


def main(argv: list[str] | None = None) -> None:
    """Return nothing; write results/concepts.json (or concepts_train.json) and the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=sae.SPLITS, default="test")
    parser.add_argument("--runs", nargs="+", default=list(RUNS), help="saved SAE names in models/ag_news/sae")
    parser.add_argument("--min-word-documents", type=int, default=MIN_WORD_DOCUMENTS)
    parser.add_argument("--batch-size", type=int, default=64, help="for the sentence encoder")
    parser.add_argument("--limit", type=int, help="first N documents of the split; files get a _limit suffix")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args(argv)
    start = time.perf_counter()
    config.set_seeds(args.seed)
    name = "concepts" + ("" if args.split == "test" else f"_{args.split}") + (f"_limit{args.limit}" if args.limit else "")
    run = {
        "dataset": DATASET, "split": args.split, "seed": args.seed, "limit": args.limit, "runs": args.runs,
        "encoder": f"{ENCODER}@{ENCODER_REVISION}", "top_words": TOP_WORDS,
        "min_word_documents": args.min_word_documents, "smoothing": SMOOTHING, "random_sets": RANDOM_SETS,
        "examples": EXAMPLES,
    }
    print("config:", json.dumps(run))
    split = load_vectors(args.split, args.limit)
    train_h = load_vectors("train", None)["h"]
    model, _ = config.load_transformer(DATASET)
    head = classification_head(model)
    with torch.no_grad():
        check = head(split["h"] / split["scale"]).argmax(dim=1).numpy()
    if (check != split["predicted"]).any():
        raise ValueError("the classification layer does not reproduce the cached predictions")
    embeddings = embed(*load_encoder(), split["texts"], args.batch_size)
    shared = {"head": head, "embeddings": embeddings, "presence": word_presence(split["texts"]),
              "chi2": load_chi_square(), "min_word_documents": args.min_word_documents}
    records = [describe_run(n, split, train_h, shared, args.seed) for n in args.runs]
    content = {**run, "n_documents": len(split["ids"]), "activation_rule": "activation above zero",
               "concept_sim_source": "Le Bail et al. (2026), Eq. 5", "saes": records}
    path = data.write_json(content, f"{name}.json")
    for record in records:
        print(record["name"], json.dumps({**record["racc"], **{k: record["summary"][k] for k in METRICS},
                                          "never_active": record["summary"]["n_never_active"]}))
    run["outputs"] = [f"results/{path.name}"]
    run["runtime_seconds"] = round(time.perf_counter() - start, 1)
    data.write_json(run, f"{name}_run_log.json")
    print("wrote:", *run["outputs"], f"in {run['runtime_seconds']}s")


if __name__ == "__main__":
    main()
