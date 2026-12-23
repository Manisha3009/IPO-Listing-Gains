"""Multi-task network: one shared trunk with a regression head and a category head.

The network does not predict the listing gain from nothing. It receives an *anchor*, a
simple first estimate (the grey market premium, see anchor.py), and learns a correction:

    scaled gain = anchor + regression_head(trunk(features))
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import nn

from src.config import CATEGORIES
from src.models.classification_model import OrderedClassificationHead
from src.models.regression_model import RegressionHead


class NetworkOutput(NamedTuple):
    level: torch.Tensor  # scaled gain, anchor included
    logits: torch.Tensor  # one score per category
    sigma: torch.Tensor  # learned spread on the scaled target


class IPOMultiTaskNet(nn.Module):
    """Input -> [Linear, BatchNorm, ReLU, Dropout] × n -> two output heads."""

    def __init__(
        self,
        n_features: int,
        hidden_sizes: Sequence[int] = (32, 16),
        dropout: float = 0.5,
        n_classes: int = len(CATEGORIES),
    ):
        super().__init__()
        if n_features < 1 or not hidden_sizes:
            raise ValueError("The network needs at least one feature and one hidden layer.")
        layers: list[nn.Module] = []
        width = n_features
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        self.trunk = nn.Sequential(*layers)
        self.regression_head = RegressionHead(width)
        self.classification_head = OrderedClassificationHead(width, n_classes)
        self._initialise()

    def _initialise(self) -> None:
        """He initialisation for ReLU layers. Both heads start neutral."""
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        # A small start means the first forecasts are close to the anchor itself.
        nn.init.normal_(self.regression_head.output.weight, std=0.05)
        nn.init.zeros_(self.regression_head.output.bias)
        nn.init.zeros_(self.classification_head.sigma_layer.weight)
        nn.init.zeros_(self.classification_head.sigma_layer.bias)

    def forward(self, features: torch.Tensor, anchor: torch.Tensor) -> NetworkOutput:
        hidden = self.trunk(features)
        level = anchor + self.regression_head(hidden)
        logits, sigma = self.classification_head(hidden, level)
        return NetworkOutput(level, logits, sigma)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
