"""Tests for src/probe.py (F5); nothing is downloaded."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import config, probe


def test_seven_hidden_states() -> None:
    """DistilBERT has six transformer layers, so seven hidden states."""
    assert probe.N_STATES == 7


def test_hidden_states_shape_and_padding(tiny_dir) -> None:
    """There are n_layers + 1 pooled states, and a review's vector does not depend on its batch's padding."""
    model, tokenizer = config.load_model_dir(tiny_dir)
    texts = ["a good film", "a dull plot , bad film !"]
    states = probe.hidden_states(model, tokenizer, texts, max_length=12, batch_size=2)
    assert states.shape == (2, model.config.n_layers + 1, model.config.dim)
    alone = probe.hidden_states(model, tokenizer, texts[:1], max_length=12, batch_size=1)
    np.testing.assert_allclose(states[0], alone[0], atol=1e-5)


def test_mean_pool_ignores_masked_positions() -> None:
    """Masked positions add nothing to the mean."""
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    pooled = probe.mean_pool(hidden, torch.tensor([[1, 1, 0]]))
    assert pooled.tolist() == [[2.0, 3.0]]


def test_thirds_use_train_cut_points_only() -> None:
    """Cut points come from the train positions; extreme test values do not move them."""
    values = np.array([1, 2, 3, 4, 5, 6, 1000, -1000])
    labels = probe.thirds(values, np.arange(6))
    assert labels[:6].tolist() == [0, 0, 1, 1, 2, 2]
    assert labels[6] == 2 and labels[7] == 0


def test_control_labels_keep_counts_and_seed() -> None:
    """A control labelling has the same class counts and is the same under the same seed."""
    labels = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    first = probe.control_labels(labels, np.random.default_rng(config.SEED))
    again = probe.control_labels(labels, np.random.default_rng(config.SEED))
    assert np.bincount(first).tolist() == np.bincount(labels).tolist()
    assert first.tolist() == again.tolist()


def _sentence(heads: list[int]):
    """Return a fake parsed sentence whose token i has head heads[i] (the root is its own head)."""
    tokens = []
    for i in range(len(heads)):
        tokens.append(SimpleNamespace(index=i))
    for token in tokens:
        chain, i = [], token.index
        while heads[i] != i:
            i = heads[i]
            chain.append(tokens[i])
        token.ancestors = chain
    return tokens


def test_tree_depth_and_doc_depth() -> None:
    """Depth counts the tokens on the longest root-to-leaf path; a document averages its sentences."""
    chain = _sentence([1, 2, 2])  # 0 -> 1 -> 2 (root): depth 3
    flat = _sentence([0, 0, 0])  # root with two children: depth 2
    assert probe.tree_depth(chain) == 3
    assert probe.tree_depth(flat) == 2
    assert probe.doc_depth(SimpleNamespace(sents=[chain, flat])) == 2.5


def test_tree_depth_on_a_spacy_doc() -> None:
    """The same rule on a real spaCy Doc built from given heads (no model needed)."""
    spacy = pytest.importorskip("spacy")
    doc = spacy.tokens.Doc(spacy.vocab.Vocab(), words=["the", "film", "was", "good"], heads=[1, 2, 2, 2],
                           deps=["det", "nsubj", "ROOT", "acomp"])
    assert probe.tree_depth(doc[:]) == 3


def _synthetic():
    """Return (states, labels, controls, train_idx, test_idx): one variant, one informative dimension."""
    rng = np.random.default_rng(0)
    n = 90
    sentiment = np.array([0, 1] * (n // 2))
    states = rng.normal(size=(n, probe.N_STATES, 5)).astype(np.float32)
    states[:, 3, 0] += 4 * sentiment
    raw = {"length": rng.integers(10, 400, size=n), "sentiment": sentiment}
    train_idx, test_idx = probe.probe_split(sentiment.tolist(), config.SEED)
    labels, controls = probe.property_labels(raw, train_idx, config.SEED)
    return {"finetuned": states}, labels, controls, train_idx, test_idx


def test_probing_table_rows_baselines_and_determinism() -> None:
    """Every row carries both baselines and selectivity; two runs are identical."""
    args = _synthetic()
    table = probe.probing_table(*args, config.SEED)
    assert list(table.columns) == probe.COLUMNS
    assert len(table) == probe.N_STATES * 2
    assert sorted(table["layer"].unique().tolist()) == list(range(7))
    assert table[["majority", "control_accuracy"]].notna().all().all()
    np.testing.assert_allclose(table["selectivity"], table["accuracy"] - table["control_accuracy"])
    assert table.equals(probe.probing_table(*_synthetic(), config.SEED))
    informative = table[(table["property"] == "sentiment") & (table["layer"] == 3)].iloc[0]
    assert informative["accuracy"] > informative["majority"]


def test_probe_split_is_stratified_70_30() -> None:
    """The split is 70/30 and keeps the label balance."""
    labels = [0] * 50 + [1] * 50
    train_idx, test_idx = probe.probe_split(labels, config.SEED)
    assert (len(train_idx), len(test_idx)) == (70, 30)
    assert sum(labels[i] for i in test_idx) == 15


def test_limit_positions_keep_both_classes() -> None:
    """A --limit subset is seeded, sorted and keeps both labels even when the file is sorted by label."""
    labels = [0] * 50 + [1] * 50
    kept = probe.limit_positions(labels, 20, config.SEED)
    assert kept == sorted(kept) == probe.limit_positions(labels, 20, config.SEED)
    assert sum(labels[i] for i in kept) == 10
