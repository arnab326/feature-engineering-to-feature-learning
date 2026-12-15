"""F8, F9: the concept metrics and their baselines, on hand-built autoencoders and texts."""

import itertools
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from src import concepts, config, sae


def identity_sae(size: int = 4) -> sae.TopKSAE:
    """Return an autoencoder whose reconstruction of z is z itself."""
    model = sae.TopKSAE(d=size, m=20, k=3, n_classes=2)
    with torch.no_grad():
        model.w_dec.zero_()
        model.w_dec[:size, :size] = torch.eye(size)
    return model


def head(cls: torch.Tensor) -> torch.Tensor:
    """Return two logits: class 1 when the first coordinate exceeds the second."""
    return torch.stack([cls[:, 1], cls[:, 0]], dim=1)


def codes_of(rows: list[list[float]]) -> torch.Tensor:
    """Return z of width 20 from the first coordinates of each row."""
    z = torch.zeros(len(rows), 20)
    for i, row in enumerate(rows):
        z[i, : len(row)] = torch.tensor(row)
    return z


def test_class_latents_are_the_first_twenty_or_the_most_active_for_topk() -> None:
    z = torch.zeros(3, 30)
    z[:, 25] = 5.0
    z[0, 2] = 1.0
    assert concepts.class_latents("classifsae", z) == list(range(20))
    assert concepts.class_latents("topk", z, count=3) == [25, 2, 0]


def test_flip_rate_is_over_activating_documents_and_the_baseline_takes_another_latent() -> None:
    model = identity_sae()
    z = codes_of([[2.0, 1.0], [1.0, 2.0], [0.0, 1.0]])
    base = concepts.predictions(model, z, head, 1.0)
    assert base.tolist() == [1, 0, 0]
    result = concepts.flip_rate(model, z, 0, head, 1.0, base, np.random.default_rng(0))
    assert result["n_flipped"] == 1 and result["flip_rate"] == 0.5  # only document 0 changes label
    assert result["n_baseline_documents"] == 2
    assert result["flip_rate_baseline_random_latent"] == 0.5  # document 1 changes without latent 1
    assert concepts.flip_rate(model, z, 3, head, 1.0, base, np.random.default_rng(0))["flip_rate"] is None


def test_other_active_latent_never_returns_the_concept() -> None:
    row = np.array([1.0, 0.0, 2.0])
    drawn = {concepts.other_active_latent(row, 0, np.random.default_rng(i)) for i in range(20)}
    assert drawn == {2}
    assert concepts.other_active_latent(np.array([1.0, 0.0]), 0, np.random.default_rng(0)) is None


def test_mean_pairwise_cosine_matches_the_pairs() -> None:
    rows = np.random.default_rng(0).standard_normal((6, 4))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    pairs = [a @ b for a, b in itertools.combinations(rows, 2)]
    assert concepts.mean_pairwise_cosine(rows) == pytest.approx(np.mean(pairs))
    assert concepts.mean_pairwise_cosine(rows[:1]) is None


def test_racc_uses_only_the_chosen_concepts_and_carries_baselines() -> None:
    model = identity_sae()
    z = codes_of([[2.0, 1.0], [0.0, 1.0]])
    result = concepts.racc(model, z, [1], head, 1.0, np.array([1, 0]), np.array([1, 1]))
    assert result["agreement_with_model"] == 0.5  # without latent 0 both documents become class 0
    assert result["agreement_with_model_baseline_majority"] == 0.5
    assert result["accuracy"] == 0.0 and result["accuracy_baseline_full_model"] == 0.5


def test_enriched_words_and_their_overlap_with_chi_square() -> None:
    texts = ["oil price the", "oil price the", "oil price the", "match goal the", "match goal the", "match goal the"]
    words, matrix = concepts.word_presence(texts)
    found = concepts.enriched_words(words, matrix, np.array([0, 1, 2]))
    assert [w["word"] for w in found] == ["oil", "price"]  # "the" is everywhere, so its log-odds are not positive
    overlap = concepts.chi_square_overlap(["oil", "price"], 2, {1: {"match"}, 2: {"oil"}}, 100, 50)
    assert overlap == {"chi2_overlap": 0.5, "chi2_overlap_baseline_chance": 0.5,
                       "chi2_overlap_baseline_other_classes": 0.0}
    assert concepts.enriched_words(words, matrix, np.arange(6)) == []


def test_main_writes_every_concept_with_baselines_and_keeps_dead_ones(tmp_path, monkeypatch) -> None:
    n, d = 40, 8
    entry = replace(config.DATASETS["ag_news"], models_dir=tmp_path / "models")
    monkeypatch.setitem(config.DATASETS, "ag_news", entry)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    texts = [("oil price rise" if i % 2 else "match goal score") for i in range(n)]
    gold = [2 if i % 2 else 1 for i in range(n)]
    monkeypatch.setattr(concepts.data, "load_dataset_split", lambda dataset, split: (texts, gold, list(range(n))))

    torch.manual_seed(0)
    h = torch.randn(n, d)
    model = sae.TopKSAE(d, 24, 4, 4)
    with torch.no_grad():
        model.b_enc[3] = -1e6  # concept 3 can never be active
    for name, kind in (("classifsae_lambda1", "classifsae"), ("topk", "topk")):
        sae.save_sae(model, sae.Settings(model=kind, m=24, k=4), 1.0, concepts.sae_path(name))

    class Linear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_classifier = torch.nn.Linear(d, d)
            self.classifier = torch.nn.Linear(d, 4)

    stand_in = Linear()
    with torch.no_grad():
        predicted = concepts.classification_head(stand_in)(h).argmax(dim=1).numpy()
    for split in sae.SPLITS:
        path = sae.cache_path("ag_news", split, None)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, h=h.numpy(), predicted=predicted, ids=np.arange(n), scale=np.array(1.0))
    monkeypatch.setattr(config, "load_transformer", lambda dataset: (stand_in, None))
    monkeypatch.setattr(concepts, "load_encoder", lambda: (None, None))
    unit = np.eye(2, dtype=np.float32)[[i % 2 for i in range(n)]]
    monkeypatch.setattr(concepts, "embed", lambda model, tokenizer, rows, batch_size: unit)
    concepts.data.write_json(
        {"vocabulary_size": 6, "top_per_class": 2,
         "terms": [{"label": label, "term": term} for label, term in enumerate(["a", "goal", "oil", "b"])]},
        "chi2_selected_ag_news.json")

    arguments = ["--runs", "classifsae_lambda1", "topk"]
    concepts.main(arguments)
    path = tmp_path / "results" / "concepts.json"
    first = path.read_bytes()
    content = json.loads(first)
    main_run = content["saes"][0]
    assert main_run["concept_ids"] == list(range(20))
    assert len(main_run["concepts"]) == 20
    dead = main_run["concepts"][3]
    assert dead["n_active"] == 0 and dead["flip_rate"] is None and dead["dominant_class"] is None
    for record in main_run["concepts"]:
        assert set(concepts.METRICS) <= set(record)
    assert len(content["saes"][1]["concept_ids"]) == 20
    concepts.main(arguments)
    assert path.read_bytes() == first
    assert asdict(sae.Settings())["m"] == 768
