"""Training: loss, optimiser, loops, early stopping, scheduling and the seed ensemble."""
from __future__ import annotations

import copy
import logging
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import CATEGORY_BOUNDS, TrainConfig, gain_to_category_index
from src.data.dataset import Batch, IPODataset, make_loader
from src.data.preprocessing import TabularPreprocessor
from src.features.feature_engineering import compress_gain, expand_gain
from src.models.anchor import GainAnchor
from src.models.model import IPOMultiTaskNet

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def recency_weights(dates: pd.Series, reference: pd.Timestamp, half_life: float) -> np.ndarray:
    """Give recent IPOs more influence, because market regimes change."""
    age_years = (reference - dates).dt.days.clip(lower=0).to_numpy(dtype=float) / 365.25
    return 0.5 ** (age_years / half_life)


class MultiTaskLoss(nn.Module):
    """Weighted Huber loss for the gain plus weighted cross-entropy for the category."""

    def __init__(self, huber_delta: float, classification_weight: float):
        super().__init__()
        self.huber = nn.HuberLoss(delta=huber_delta, reduction="none")
        self.cross_entropy = nn.CrossEntropyLoss(reduction="none")
        self.classification_weight = classification_weight

    def forward(self, output, batch: Batch):
        total_weight = batch.weight.sum()
        regression = (self.huber(output.level, batch.level) * batch.weight).sum() / total_weight
        classification = (
            self.cross_entropy(output.logits, batch.category) * batch.weight
        ).sum() / total_weight
        loss = regression + self.classification_weight * classification
        return loss, regression, classification


@dataclass
class MemberResult:
    state_dict: dict
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


def _run_epoch(model, loader, criterion, optimizer=None, grad_clip: float = 0.0) -> dict:
    training = optimizer is not None
    model.train(training)
    totals, weight_sum = np.zeros(3), 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            output = model(batch.features, batch.anchor)  # forward propagation
            loss, regression, classification = criterion(output, batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()  # backpropagation
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            weight = float(batch.weight.sum())
            totals += weight * np.array([loss.item(), regression.item(), classification.item()])
            weight_sum += weight
    loss, regression, classification = totals / max(weight_sum, 1e-9)
    return {"loss": loss, "regression": regression, "classification": classification}


def train_member(
    train_set: IPODataset, val_set: IPODataset, cutpoints: np.ndarray, config: TrainConfig,
    seed: int,
) -> MemberResult:
    """Train one network and return the weights of its best validation epoch."""
    set_seed(seed)
    model = IPOMultiTaskNet(train_set.features.shape[1], config.hidden_sizes, config.dropout)
    model.classification_head.set_cutpoints(torch.as_tensor(cutpoints, dtype=torch.float32))
    criterion = MultiTaskLoss(config.huber_delta, config.classification_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=config.lr_factor, patience=config.lr_patience, min_lr=1e-5
    )
    train_loader = make_loader(train_set, config.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_set, 512, shuffle=False, seed=seed)

    result = MemberResult(state_dict=copy.deepcopy(model.state_dict()))
    for epoch in range(1, config.max_epochs + 1):
        train_stats = _run_epoch(model, train_loader, criterion, optimizer, config.grad_clip)
        val_stats = _run_epoch(model, val_loader, criterion)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step(val_stats["loss"])
        result.history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_stats["loss"], 5),
                "val_loss": round(val_stats["loss"], 5),
                "train_regression_loss": round(train_stats["regression"], 5),
                "val_regression_loss": round(val_stats["regression"], 5),
                "train_classification_loss": round(train_stats["classification"], 5),
                "val_classification_loss": round(val_stats["classification"], 5),
                "learning_rate": learning_rate,
            }
        )
        if val_stats["loss"] < result.best_val_loss - 1e-4:  # checkpoint the best epoch
            result.best_val_loss = val_stats["loss"]
            result.best_epoch = epoch
            result.state_dict = copy.deepcopy(model.state_dict())
        elif epoch - result.best_epoch >= config.patience:
            logger.info("seed %d stopped early at epoch %d", seed, epoch)
            break
    return result


@dataclass
class FittedModel:
    """Everything needed to turn raw features into a forecast."""

    preprocessor: TabularPreprocessor
    anchor: GainAnchor
    scale: float
    members: list[IPOMultiTaskNet]
    results: list[MemberResult] = field(default_factory=list)

    def predict(self, features: pd.DataFrame) -> dict[str, np.ndarray]:
        """Average the ensemble on the scaled target, then convert back to percent."""
        filled = self.anchor.fill_gmp(features)
        x = torch.as_tensor(self.preprocessor.transform(filled), dtype=torch.float32)
        anchor = self.anchor.compute(filled) / self.scale
        anchor_tensor = torch.as_tensor(anchor, dtype=torch.float32)
        levels, sigmas, shares = [], [], []
        with torch.no_grad():
            for member in self.members:
                output = member(x, anchor_tensor)
                levels.append(output.level.numpy().astype(float))
                sigmas.append(output.sigma.numpy().astype(float))
                shares.append(output.logits.exp().numpy().astype(float))
        stacked = np.stack(levels)
        level = stacked.mean(axis=0)
        gain = expand_gain(level * self.scale)
        return {
            "level": level,
            "sigma": np.stack(sigmas).mean(axis=0),
            "gain": gain,
            # Decision rule for ordered classes: the category that holds the median of the
            # predicted distribution. It keeps the expected category error smallest and
            # always agrees with the predicted percentage.
            "category": np.searchsorted(CATEGORY_BOUNDS, gain, side="right"),
            "anchor_gain": expand_gain(anchor * self.scale),
            "category_scores": np.stack(shares).mean(axis=0),
            "member_spread": expand_gain(stacked * self.scale).std(axis=0),
        }


def build_member(n_features: int, config: TrainConfig, state_dict: dict) -> IPOMultiTaskNet:
    model = IPOMultiTaskNet(n_features, config.hidden_sizes, config.dropout)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def fit_model(
    features_train: pd.DataFrame, gains_train: np.ndarray, weights: np.ndarray,
    features_val: pd.DataFrame, gains_val: np.ndarray, config: TrainConfig,
) -> FittedModel:
    """Fit anchor, preprocessor and ensemble. Only training rows define statistics."""
    anchor = GainAnchor().fit(features_train, gains_train, weights)
    filled_train, filled_val = anchor.fill_gmp(features_train), anchor.fill_gmp(features_val)
    preprocessor = TabularPreprocessor(min_coverage=config.min_feature_coverage)
    x_train = preprocessor.fit_transform(filled_train)
    x_val = preprocessor.transform(filled_val)

    anchor_train, anchor_val = anchor.compute(filled_train), anchor.compute(filled_val)
    scale = float(np.std(compress_gain(gains_train) - anchor_train)) or 1.0

    def dataset(x, base, gains, weight=None) -> IPODataset:
        categories = np.array([gain_to_category_index(gain) for gain in gains])
        return IPODataset(x, base / scale, compress_gain(gains) / scale, categories, weight)

    train_set = dataset(x_train, anchor_train, gains_train, weights)
    val_set = dataset(x_val, anchor_val, gains_val)
    cutpoints = compress_gain(np.array(CATEGORY_BOUNDS)) / scale
    results = [
        train_member(train_set, val_set, cutpoints, config, config.seed + index)
        for index in range(config.ensemble_size)
    ]
    members = [build_member(x_train.shape[1], config, r.state_dict) for r in results]
    return FittedModel(preprocessor, anchor, scale, members, results)
