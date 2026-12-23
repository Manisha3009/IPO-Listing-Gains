"""Anchor: the simple first estimate that the network corrects.

Scenario B uses the grey market premium. If no GMP is known, a ridge regression estimates
the GMP level that the subscription demand would normally go with. Scenario A has neither,
so its anchor is one constant, the recency-weighted average of past gains.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.features.feature_engineering import compress_gain

DEMAND_FEATURES = ("subscription_demand_score", "qib_demand", "nii_demand", "retail_demand_score")
MIN_GMP_ROWS = 40


@dataclass
class GainAnchor:
    kind: str = "constant"  # "constant" or "gmp"
    constant: float = 0.0
    intercept: float = 0.0
    coefficients: dict[str, float] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)

    def fit(self, features: pd.DataFrame, gains: np.ndarray, weights: np.ndarray) -> GainAnchor:
        self.constant = float(np.average(compress_gain(gains), weights=weights))
        known = features["gmp_score"].notna() if "gmp_score" in features else None
        if known is None or known.sum() < MIN_GMP_ROWS:
            self.kind = "constant"
            return self
        from sklearn.linear_model import Ridge

        self.kind = "gmp"
        demand = features[list(DEMAND_FEATURES)]
        self.medians = demand.median().to_dict()
        ridge = Ridge(alpha=5.0).fit(
            demand[known].fillna(self.medians).to_numpy(), features.loc[known, "gmp_score"]
        )
        self.intercept = float(ridge.intercept_)
        self.coefficients = dict(zip(DEMAND_FEATURES, map(float, ridge.coef_), strict=True))
        return self

    def implied_gmp(self, features: pd.DataFrame) -> np.ndarray:
        demand = features[list(DEMAND_FEATURES)].fillna(self.medians)
        weights = np.array([self.coefficients[name] for name in DEMAND_FEATURES])
        return self.intercept + demand.to_numpy(dtype=float) @ weights

    def fill_gmp(self, features: pd.DataFrame) -> pd.DataFrame:
        """Replace a missing GMP score by the level that demand implies."""
        if self.kind != "gmp":
            return features
        filled = features.copy()
        score = features["gmp_score"].to_numpy(dtype=float)
        filled["gmp_score"] = np.where(np.isnan(score), self.implied_gmp(features), score)
        return filled

    def compute(self, filled: pd.DataFrame) -> np.ndarray:
        """Anchor on the compressed gain scale, for features already passed to fill_gmp."""
        if self.kind == "gmp":
            return filled["gmp_score"].to_numpy(dtype=float)
        return np.full(len(filled), self.constant)

    def to_dict(self) -> dict:
        return asdict(self)
