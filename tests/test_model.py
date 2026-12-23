"""Network, loss, training loop, metrics and artifact handling."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.config import ARTIFACT_DIR, CATEGORIES, SCENARIO_B, SCENARIOS, TrainConfig
from src.data.dataset import IPODataset, make_loader
from src.inference.predict import ArtifactError, ModelRegistry, verify_manifest
from src.models.model import IPOMultiTaskNet, count_parameters
from src.training.metrics import classification_metrics, regression_metrics
from src.training.train import MultiTaskLoss, train_member


def test_output_shapes_and_valid_category_shares():
    model = IPOMultiTaskNet(12, (16, 8), 0.2).eval()
    output = model(torch.randn(5, 12), torch.zeros(5))
    assert output.level.shape == (5,)
    assert output.logits.shape == (5, len(CATEGORIES))
    assert (output.sigma > 0).all()
    torch.testing.assert_close(output.logits.exp().sum(dim=1), torch.ones(5), atol=1e-4, rtol=0)


def test_architecture_contains_the_required_layers():
    model = IPOMultiTaskNet(10, (32, 16), 0.5)
    kinds = [type(layer).__name__ for layer in model.trunk]
    assert kinds == ["Linear", "BatchNorm1d", "ReLU", "Dropout"] * 2
    assert count_parameters(model) > 0
    with pytest.raises(ValueError):
        IPOMultiTaskNet(0)


def test_anchor_moves_the_forecast_one_to_one():
    model = IPOMultiTaskNet(6, (8,), 0.0).eval()
    x = torch.randn(4, 6)
    shift = model(x, torch.full((4,), 1.5)).level - model(x, torch.zeros(4)).level
    torch.testing.assert_close(shift, torch.full((4,), 1.5))


def test_higher_level_gives_higher_category():
    model = IPOMultiTaskNet(4, (8,), 0.0).eval()
    x = torch.zeros(3, 4)
    choice = model(x, torch.tensor([-5.0, 0.0, 5.0])).logits.argmax(dim=1)
    assert choice[0] == 0 and choice[2] == len(CATEGORIES) - 1
    assert (choice.diff() >= 0).all()


def _toy_data(n: int = 200, seed: int = 0) -> IPODataset:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5)).astype(np.float32)
    level = 1.2 * x[:, 0] - 0.8 * x[:, 1]
    return IPODataset(x, np.zeros(n), level, np.digitize(level, [-1, 0, 1]))


def test_backpropagation_reaches_every_parameter():
    data = _toy_data(32)
    model = IPOMultiTaskNet(5, (16, 8), 0.0)
    batch = next(iter(make_loader(data, 32, False, 0)))
    loss, _, _ = MultiTaskLoss(1.0, 0.5)(model(batch.features, batch.anchor), batch)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_learns_and_is_reproducible():
    config = TrainConfig(hidden_sizes=(16,), dropout=0.0, max_epochs=40, patience=40)
    train, val = _toy_data(300, 0), _toy_data(100, 1)
    cutpoints = np.array([-1.0, 0.0, 1.0])
    first = train_member(train, val, cutpoints, config, seed=3)
    second = train_member(train, val, cutpoints, config, seed=3)
    assert first.best_val_loss < 0.5 * first.history[0]["val_loss"]
    assert first.history == second.history
    for key, value in first.state_dict.items():
        torch.testing.assert_close(value, second.state_dict[key])


def test_early_stopping_keeps_the_best_epoch():
    config = TrainConfig(hidden_sizes=(8,), max_epochs=200, patience=3, learning_rate=0.05)
    result = train_member(
        _toy_data(100), _toy_data(40, 9), np.array([-1.0, 0.0, 1.0]), config, seed=1
    )
    losses = [row["val_loss"] for row in result.history]
    assert len(losses) < 200
    assert len(losses) - result.best_epoch == 3
    assert result.best_val_loss <= losses[-1] + 1e-5


def test_metrics_match_scikit_learn():
    from sklearn import metrics as sk

    rng = np.random.default_rng(1)
    actual, predicted = rng.normal(size=50), rng.normal(size=50)
    ours = regression_metrics(actual, predicted)
    assert ours["mae"] == pytest.approx(sk.mean_absolute_error(actual, predicted))
    assert ours["r2"] == pytest.approx(sk.r2_score(actual, predicted))
    assert ours["rmse"] == pytest.approx(sk.mean_squared_error(actual, predicted) ** 0.5)
    a, p = rng.integers(0, 4, 80), rng.integers(0, 4, 80)
    ours = classification_metrics(a, p)
    assert ours["f1_macro"] == pytest.approx(sk.f1_score(a, p, average="macro"))
    assert ours["accuracy"] == pytest.approx(sk.accuracy_score(a, p))
    assert ours["confusion_matrix"] == sk.confusion_matrix(a, p).tolist()


def test_pipeline_writes_complete_metrics(trained_dir):
    for scenario in SCENARIOS:
        metrics = json.loads((trained_dir / "vtest" / scenario / "metrics.json").read_text())
        assert {"mae", "mse", "rmse", "r2"} <= set(metrics["test"]["regression"])
        assert metrics["data_label"] == "synthetic"
        assert "Ridge regression" in metrics["baselines"]["regression"]
        assert metrics["split"]["train"]["last_open_date"] < metrics["split"]["test"][
            "first_open_date"]


def test_damaged_artifact_is_not_loaded(trained_dir, tmp_path):
    import shutil

    copy = tmp_path / "artifacts"
    shutil.copytree(trained_dir, copy)
    file = copy / "vtest" / SCENARIO_B / "model.pt"
    file.write_bytes(file.read_bytes()[:-1] + b"0")
    with pytest.raises(ArtifactError, match="changed"):
        ModelRegistry(copy).load()


def test_committed_model_is_intact_and_trained_on_real_data():
    registry = ModelRegistry(ARTIFACT_DIR)
    registry.load()
    assert registry.manifest["data_label"] == "real"
    assert verify_manifest(ARTIFACT_DIR / registry.version)["dataset_rows"] > 700
