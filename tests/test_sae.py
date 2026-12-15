"""F6, F7: the autoencoder, its losses, the cache and the stop rule, on synthetic data and a tiny model."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from src import config, sae

SMALL = sae.Settings(m=32, k=4, aux_k=8, batch_size=32, epochs=30, lr=5e-3, dead_after=64)


def synthetic(n: int = 128, d: int = 16, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return scaled vectors with structure and a label readable from them."""
    rng = np.random.default_rng(seed)
    codes = rng.random((n, 8)) * (rng.random((n, 8)) < 0.4)
    vectors = (codes @ rng.standard_normal((8, d))).astype(np.float32)
    vectors *= np.float32(sae.scale_factor(vectors))
    return torch.from_numpy(vectors), torch.from_numpy((codes[:, 0] > 0).astype(np.int64))


def test_scale_factor_gives_mean_norm_sqrt_d() -> None:
    vectors = np.random.default_rng(1).standard_normal((50, 9)) * 7
    scaled = vectors * sae.scale_factor(vectors)
    assert np.linalg.norm(scaled, axis=1).mean() == pytest.approx(3.0)


def test_sparse_code_keeps_at_most_k_non_negative_values() -> None:
    model = sae.TopKSAE(d=4, m=20, k=3, n_classes=2)
    pre = torch.tensor([[5.0, -1.0, 2.0, 4.0] + [-3.0] * 16, [-1.0] * 20])
    z = model.sparse_code(pre)
    assert z[0, :4].tolist() == [5.0, 0.0, 2.0, 4.0]
    assert z[0, 4:].abs().sum() == 0
    assert z[1].abs().sum() == 0  # the largest pre-activations are negative


def test_sparsity_loss_penalises_only_beyond_each_latents_allowance() -> None:
    z = torch.tensor([[3.0, 0.0], [2.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    # gamma 0.5 of 4 documents: two free per latent; latent 0 has 1.0 left over
    assert float(sae.sparsity_loss(z, 0.5)) == pytest.approx(1.0 / 4)
    assert float(sae.sparsity_loss(z, 1.0)) == 0.0


def test_classifier_reads_only_the_first_twenty_latents() -> None:
    model = sae.TopKSAE(d=4, m=32, k=4, n_classes=3)
    z = torch.zeros(2, 32)
    z[1, sae.N_CLASS_LATENTS :] = 9.0
    logits = model.classify(z)
    assert torch.equal(logits[0], logits[1])


def test_auxiliary_loss_reaches_dead_latents_only() -> None:
    model = sae.TopKSAE(d=4, m=20, k=2, n_classes=2)
    pre = model.pre_activations(torch.randn(6, 4))
    residual = torch.randn(6, 4)
    none_dead = torch.zeros(20, dtype=torch.bool)
    assert float(sae.auxiliary_loss(model, pre, residual, none_dead, 3)) == 0.0
    dead = none_dead.clone()
    dead[5] = True
    sae.auxiliary_loss(model, pre, residual, dead, 3).backward()
    assert model.w_enc.grad[5].abs().sum() > 0
    assert model.w_enc.grad[~dead].abs().sum() == 0


def test_topk_baseline_has_no_classification_or_sparsity_weight() -> None:
    assert replace(SMALL, model="topk").weights() == (0.0, 0.0)
    assert SMALL.weights() == (SMALL.lambda_cls, SMALL.sparse_weight)
    with pytest.raises(ValueError):
        replace(SMALL, m=10)


def test_training_lowers_the_error_keeps_unit_columns_and_repeats() -> None:
    h, predicted = synthetic()
    model, history, stopped = sae.train_sae(h, predicted, 2, SMALL)
    again, _, _ = sae.train_sae(h, predicted, 2, SMALL)
    assert stopped is None
    assert history[-1]["recon"] < history[0]["recon"]
    assert torch.allclose(model.w_dec.norm(dim=0), torch.ones(SMALL.m), atol=1e-5)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))


def test_statistics_carry_their_baselines() -> None:
    h, predicted = synthetic()
    model, _, _ = sae.train_sae(h, predicted, 2, SMALL)
    stats = sae.training_statistics(model, h, predicted, SMALL)
    assert 0 <= stats["dead_latents"] <= SMALL.m
    assert stats["fraction_variance_unexplained_baseline"] == 1.0
    assert stats["label_agreement_baseline"] == pytest.approx(float(predicted.bincount().max()) / len(predicted))
    baseline = sae.training_statistics(model, h, predicted, replace(SMALL, model="topk"))
    assert baseline["label_agreement"] is None


def test_non_finite_input_stops_training() -> None:
    h, predicted = synthetic()
    h[0, 0] = math.nan
    _, _, stopped = sae.train_sae(h, predicted, 2, SMALL)
    assert "not finite" in stopped


def test_extract_gives_the_cls_state_and_the_predicted_label(tiny_dir) -> None:
    model, tokenizer = config.load_model_dir(tiny_dir)
    texts = ["a good film", "dull plot", "great film"]
    vectors, labels = sae.extract(model, tokenizer, texts, 12, 2, "cpu")
    batch = tokenizer(texts[2:], return_tensors="pt")
    with torch.no_grad():
        output = model(**batch, output_hidden_states=True)
    assert vectors.shape == (3, 8)
    assert np.allclose(vectors[2], output.hidden_states[-1][0, 0].numpy(), atol=1e-6)
    assert labels[2] == int(output.logits.argmax())


def fake_repository(tmp_path, monkeypatch, tiny_dir, size: int = 40) -> None:
    """Return nothing; point results, the model loader and the splits at temporary stand-ins."""
    entry = replace(config.DATASETS["ag_news"], models_dir=tmp_path / "models")
    monkeypatch.setitem(config.DATASETS, "ag_news", entry)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "load_transformer", lambda dataset, device="cpu": config.load_model_dir(tiny_dir, device))
    words = ["a", "good", "bad", "film", "plot", "dull", "great"]
    texts = [f"{words[i % 7]} {words[(i * 3) % 7]} film" for i in range(size)]
    monkeypatch.setattr(sae.data, "load_dataset_split", lambda dataset, split: (texts, [0] * size, list(range(size))))


def fake_vectors(monkeypatch) -> None:
    """Return nothing; replace the tiny model's vectors, which are all but identical, with structured ones."""
    def extract(model, tokenizer, texts, max_length, batch_size, device):
        h, predicted = synthetic(len(texts), d=8)
        return h.numpy(), predicted.numpy()

    monkeypatch.setattr(sae, "extract", extract)


def test_a_last_batch_of_one_document_is_left_out() -> None:
    h, predicted = synthetic(65)
    _, history, stopped = sae.train_sae(h, predicted, 2, replace(SMALL, epochs=3))
    assert all(math.isfinite(row["recon"]) and row["recon"] < 100 for row in history)


def test_cache_is_scaled_on_train_and_reused_without_a_model(tmp_path, monkeypatch, tiny_dir) -> None:
    fake_repository(tmp_path, monkeypatch, tiny_dir)
    first = sae.cached_vectors("ag_news", None, 8, "cpu", None, False)
    assert np.linalg.norm(first["train"]["h"], axis=1).mean() == pytest.approx(math.sqrt(8), rel=1e-5)
    assert float(first["test"]["scale"]) == float(first["train"]["scale"])
    assert "labels" not in first["train"]

    def no_model(*args, **kwargs):
        raise AssertionError("the language model was loaded again")

    monkeypatch.setattr(config, "load_transformer", no_model)
    again = sae.cached_vectors("ag_news", None, 8, "cpu", None, False)
    assert np.array_equal(first["train"]["h"], again["train"]["h"])


def test_main_runs_each_lambda_and_writes_the_dead_count(tmp_path, monkeypatch, tiny_dir) -> None:
    fake_repository(tmp_path, monkeypatch, tiny_dir)
    fake_vectors(monkeypatch)
    arguments = ["--model", "classifsae", "--m", "24", "--k", "8", "--batch-size", "8", "--epochs", "3",
                 "--lr", "0.005", "--lambda-cls", "0.1", "1"]
    sae.main(arguments)
    path = tmp_path / "results" / "sae_training_classifsae.json"
    first = path.read_bytes()
    content = json.loads(first)
    assert [run["settings"]["lambda_cls"] for run in content["runs"]] == [0.1, 1.0]
    assert all("dead_latents" in run and run["status"] == "ok" for run in content["runs"])
    assert (tmp_path / "models" / "sae" / "classifsae_lambda0.1.pt").is_file()
    sae.main(arguments)
    assert path.read_bytes() == first


def test_main_stops_when_most_latents_are_dead(tmp_path, monkeypatch, tiny_dir) -> None:
    fake_repository(tmp_path, monkeypatch, tiny_dir)
    fake_vectors(monkeypatch)
    with pytest.raises(SystemExit, match="more than half"):
        sae.main(["--model", "classifsae", "--m", "400", "--k", "1", "--batch-size", "40", "--epochs", "2",
                  "--lr", "0.001", "--lambda-cls", "1", "10"])
    content = json.loads((tmp_path / "results" / "sae_training_classifsae.json").read_text(encoding="utf-8"))
    assert len(content["runs"]) == 1  # the second value is not tried
    assert content["runs"][0]["weights"] is None
