"""Classification head: an ordered model for the four performance categories.

The categories are ranges of the same quantity that the regression head predicts, so the
two heads should never contradict each other. The head learns how uncertain each forecast
is (sigma) and measures how much of a bell curve around the predicted gain falls into each
category. It returns log-probabilities, which CrossEntropyLoss accepts as logits.
"""
from __future__ import annotations

import torch
from torch import nn


class OrderedClassificationHead(nn.Module):
    MIN_SIGMA = 0.05

    def __init__(self, in_features: int, n_classes: int):
        super().__init__()
        self.sigma_layer = nn.Linear(in_features, 1)
        # Category boundaries on the network's own scale. Set before training, never learned.
        self.register_buffer("cutpoints", torch.linspace(-1.0, 1.0, n_classes - 1))

    def set_cutpoints(self, cutpoints: torch.Tensor) -> None:
        if cutpoints.shape != self.cutpoints.shape:
            raise ValueError("Wrong number of category boundaries.")
        self.cutpoints.copy_(cutpoints)

    def sigma(self, hidden: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(self.sigma_layer(hidden) + 0.5) + self.MIN_SIGMA

    def forward(
        self, hidden: torch.Tensor, level: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = self.sigma(hidden)
        z = (self.cutpoints - level.unsqueeze(-1)) / sigma
        below = 0.5 * (1 + torch.erf(z / 2**0.5))
        ones = torch.ones_like(sigma)
        edges = torch.cat([torch.zeros_like(sigma), below, ones], dim=1)
        shares = torch.diff(edges, dim=1).clamp_min(1e-6)
        return shares.log(), sigma.squeeze(-1)
