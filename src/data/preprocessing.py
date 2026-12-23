"""Imputation, outlier capping, scaling and encoding, fitted on training rows only.

Scikit-learn estimates every statistic. The learned numbers are stored as plain JSON and
applied with NumPy at prediction time. The API therefore never unpickles a file and does
not need scikit-learn in memory. A test checks that both routes give identical output.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.feature_engineering import CATEGORICAL_FEATURES

LOWER_Q, UPPER_Q = 0.01, 0.99
INDICATOR_MIN_SHARE = 0.05


@dataclass
class TabularPreprocessor:
    min_coverage: int = 60
    numeric: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)
    lower: list[float] = field(default_factory=list)
    upper: list[float] = field(default_factory=list)
    medians: list[float] = field(default_factory=list)
    means: list[float] = field(default_factory=list)
    scales: list[float] = field(default_factory=list)
    indicators: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)

    # ---------------------------------------------------------------------- fitting
    def fit(self, features: pd.DataFrame) -> TabularPreprocessor:
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        candidates = [c for c in features.columns if c not in CATEGORICAL_FEATURES]
        self.numeric, self.dropped = [], {}
        for column in candidates:
            known = int(features[column].notna().sum())
            if known < self.min_coverage:
                self.dropped[column] = f"only {known} training values"
            elif features[column].nunique(dropna=True) < 2:
                self.dropped[column] = "constant in the training data"
            else:
                self.numeric.append(column)

        numeric = features[self.numeric].astype(float)
        self.lower = numeric.quantile(LOWER_Q).tolist()
        self.upper = numeric.quantile(UPPER_Q).tolist()
        capped = numeric.clip(self.lower, self.upper, axis=1)
        missing_share = numeric.isna().mean()
        self.indicators = [c for c in self.numeric if missing_share[c] >= INDICATOR_MIN_SHARE]

        imputer = SimpleImputer(strategy="median").fit(capped.to_numpy())
        scaler = StandardScaler().fit(imputer.transform(capped.to_numpy()))
        self.medians = imputer.statistics_.tolist()
        self.means = scaler.mean_.tolist()
        self.scales = scaler.scale_.tolist()

        self.categories = {}
        for column in CATEGORICAL_FEATURES:
            values = features[[column]].fillna("Unknown").astype(str)
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                values.to_numpy(dtype=object)
            )
            self.categories[column] = [str(c) for c in encoder.categories_[0]]
        return self

    # -------------------------------------------------------------------- applying
    def transform(self, features: pd.DataFrame) -> np.ndarray:
        if not self.numeric:
            raise RuntimeError("The preprocessor has not been fitted.")
        numeric = features[self.numeric].to_numpy(dtype=float)
        missing = np.isnan(numeric)
        capped = np.clip(numeric, self.lower, self.upper)
        filled = np.where(missing, np.asarray(self.medians), capped)
        blocks = [(filled - np.asarray(self.means)) / np.asarray(self.scales)]
        if self.indicators:
            positions = [self.numeric.index(c) for c in self.indicators]
            blocks.append(missing[:, positions].astype(float))
        for column, categories in self.categories.items():
            values = features[column].fillna("Unknown").astype(str).to_numpy(dtype=object)
            blocks.append((values[:, None] == np.asarray(categories, dtype=object)).astype(float))
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def fit_transform(self, features: pd.DataFrame) -> np.ndarray:
        return self.fit(features).transform(features)

    @property
    def output_names(self) -> list[str]:
        names = list(self.numeric) + [f"{c}_missing" for c in self.indicators]
        for column, categories in self.categories.items():
            names += [f"{column}={c}" for c in categories]
        return names

    # ---------------------------------------------------------------------- saving
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> TabularPreprocessor:
        return cls(**payload)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TabularPreprocessor:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def time_split(
    frame: pd.DataFrame, train_end: str, val_end: str, date_column: str = "open_date"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks for train, validation and test, ordered by issue opening date.

    A row counts as training data only if it had also listed by the end of the training
    period, because its label was unknown before that.
    """
    dates = frame[date_column].fillna(frame["listing_date"] - pd.Timedelta(days=10))
    listed = frame["listing_date"]
    train_end_ts, val_end_ts = pd.Timestamp(train_end), pd.Timestamp(val_end)
    train = ((dates <= train_end_ts) & (listed <= train_end_ts)).to_numpy()
    val = ((dates > train_end_ts) & (dates <= val_end_ts) & (listed <= val_end_ts)).to_numpy()
    test = (dates > val_end_ts).to_numpy()
    return train, val, test
