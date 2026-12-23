"""PyTorch dataset and data loaders."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Batch(NamedTuple):
    features: torch.Tensor
    anchor: torch.Tensor
    level: torch.Tensor
    category: torch.Tensor
    weight: torch.Tensor


class IPODataset(Dataset):
    """Features and anchor as inputs, scaled gain and category as targets."""

    def __init__(
        self, features: np.ndarray, anchor: np.ndarray, level: np.ndarray,
        category: np.ndarray, weight: np.ndarray | None = None,
    ):
        sizes = {len(features), len(anchor), len(level), len(category)}
        if len(sizes) != 1:
            raise ValueError("All arrays must have the same length.")
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.anchor = torch.as_tensor(anchor, dtype=torch.float32)
        self.level = torch.as_tensor(level, dtype=torch.float32)
        self.category = torch.as_tensor(category, dtype=torch.long)
        weight = np.ones(len(features)) if weight is None else weight
        self.weight = torch.as_tensor(weight, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Batch:
        return Batch(
            self.features[index], self.anchor[index], self.level[index],
            self.category[index], self.weight[index],
        )


def make_loader(dataset: IPODataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    # BatchNorm cannot normalise a single row, so a leftover batch of one is skipped.
    drop_last = shuffle and len(dataset) % batch_size == 1
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, drop_last=drop_last
    )
