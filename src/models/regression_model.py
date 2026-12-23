"""Regression head: a learned correction to the anchor, on the scaled target."""
from __future__ import annotations

import torch
from torch import nn


class RegressionHead(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.output = nn.Linear(in_features, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output(hidden).squeeze(-1)
