"""Central configuration: paths, category thresholds, split dates and model defaults.

Everything that has to stay identical between training and inference lives here, so
there is exactly one place to change it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
RAW_DIR = ROOT / "datasets" / "raw"
PROCESSED_DIR = ROOT / "datasets" / "processed"
SAMPLE_DIR = ROOT / "datasets" / "sample"
ARTIFACT_DIR = ROOT / "artifacts"

REAL_DATASET = PROCESSED_DIR / "ipo_real.csv"
SYNTHETIC_DATASET = SAMPLE_DIR / "ipo_sample_synthetic.csv"

SEED = 42

# --------------------------------------------------------------------------- targets
# Lower bounds, inclusive. A gain of exactly 0% is "Low Gain", not a loss.
CATEGORIES: tuple[str, ...] = ("Potential Loss", "Low Gain", "Moderate Gain", "Strong Gain")
CATEGORY_BOUNDS: tuple[float, ...] = (0.0, 10.0, 25.0)

SCENARIO_A = "pre_subscription"
SCENARIO_B = "post_subscription"
SCENARIOS: tuple[str, ...] = (SCENARIO_A, SCENARIO_B)

SECTORS: tuple[str, ...] = (
    "Automobile & Components",
    "Chemicals & Agri Inputs",
    "Consumer Goods & Retail",
    "Energy & Power",
    "Financial Services",
    "Healthcare & Pharma",
    "Industrials & Capital Goods",
    "Infrastructure & Construction",
    "Logistics & Business Services",
    "Media, Travel & Hospitality",
    "Metals & Mining",
    "Real Estate",
    "Technology & Telecom",
    "Textiles & Apparel",
)
IPO_TYPES: tuple[str, ...] = ("Mainboard", "SME")
SENTIMENTS: tuple[str, ...] = ("Bearish", "Neutral", "Bullish")


@dataclass(frozen=True)
class SplitConfig:
    """Calendar split on the issue opening date. Chosen before any model was trained.

    Verified GMP values start in 2023, so training runs through 2024 to contain enough of
    them. All 2026 test records come from official NSE notices and bhavcopies.
    """

    train_end: str = "2024-12-31"
    val_end: str = "2025-12-31"  # everything after this date is the test set


@dataclass
class TrainConfig:
    """Hyperparameters. They were selected on walk-forward folds that end in 2025."""

    hidden_sizes: tuple[int, ...] = (32, 16)
    dropout: float = 0.50
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 300
    patience: int = 35
    lr_patience: int = 12
    lr_factor: float = 0.5
    huber_delta: float = 1.0
    classification_weight: float = 0.5
    recency_half_life_years: float = 3.0  # an IPO three years older counts half as much
    grad_clip: float = 2.0
    ensemble_size: int = 5
    seed: int = SEED
    min_feature_coverage: int = 60  # a feature needs this many real training values
    interval_level: float = 0.80
    split: SplitConfig = field(default_factory=SplitConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def gain_to_category_index(gain_pct: float) -> int:
    """Map a listing gain percentage to a category index using CATEGORY_BOUNDS."""
    return sum(gain_pct >= bound for bound in CATEGORY_BOUNDS)


def gain_to_category(gain_pct: float) -> str:
    return CATEGORIES[gain_to_category_index(gain_pct)]


def config_from_dict(payload: dict) -> TrainConfig:
    values = dict(payload)
    values["hidden_sizes"] = tuple(values["hidden_sizes"])
    values["split"] = SplitConfig(**values["split"])
    return TrainConfig(**values)
