"""Explainable, leak-safe feature engineering.

Each feature has a FeatureSpec with its formula, the inputs it needs and the scenarios in
which those inputs exist. The same functions run in training and in the prediction API.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.config import SCENARIO_A, SCENARIO_B, SCENARIOS, SECTORS

# Reservation of a typical book-built issue under SEBI rules: 50% QIB, 15% NII, 35% retail.
QIB_WEIGHT, NII_WEIGHT, RETAIL_WEIGHT = 0.50, 0.15, 0.35
SIZE_BOUNDS_CR = (250.0, 1_000.0, 5_000.0)
SIZE_LABELS = ("Small (under ₹250 cr)", "Mid (₹250–1,000 cr)", "Large (₹1,000–5,000 cr)",
               "Mega (₹5,000 cr and above)")
SENTIMENT_SCORE = {"Bearish": -1.0, "Neutral": 0.0, "Bullish": 1.0}

RECENT_WINDOW_DAYS = 90
SECTOR_WINDOW_COUNT = 10
SHRINKAGE = 5.0
GAIN_CLIP = (-30.0, 100.0)
GAIN_KNEE = 20.0


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str
    formula: str
    description: str
    inputs: tuple[str, ...]
    scenarios: tuple[str, ...] = SCENARIOS

    def to_dict(self) -> dict:
        return asdict(self)


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec("log_issue_price", "Issue terms", "ln(issue_price)",
                "Issue price on a log scale, because prices run from ₹10 to over ₹2,000.",
                ("issue_price",)),
    FeatureSpec("log_issue_size", "Issue terms", "ln(issue_size_cr)",
                "Issue size on a log scale. Very large issues tend to list closer to their price.",
                ("issue_size_cr",)),
    FeatureSpec("valuation_score", "Valuation", "sign(pe) × ln(1 + |pe|)",
                "Price-to-earnings on a signed log scale, so loss-making issuers stay usable.",
                ("pe_ratio",)),
    FeatureSpec("leverage_score", "Company financials", "ln(1 + max(debt_to_equity, 0))",
                "Balance-sheet leverage with extreme ratios compressed.",
                ("debt_to_equity",)),
    FeatureSpec("revenue_growth_score", "Company financials", "tanh(revenue_growth / 50)",
                "Revenue growth squeezed to the range -1 to 1.",
                ("revenue_growth",)),
    FeatureSpec("profitability_score", "Company financials", "tanh(profit_growth / 50)",
                "Profit growth squeezed to the range -1 to 1.",
                ("profit_growth",)),
    FeatureSpec("market_momentum", "Market", "index % change over the previous 30 days",
                "Nifty 50 momentum known at the prediction time.",
                ("market_index_performance",)),
    FeatureSpec("market_sentiment_score", "Market", "Bearish = -1, Neutral = 0, Bullish = 1",
                "Market sentiment as an ordered score.",
                ("market_sentiment",)),
    FeatureSpec("recent_ipo_gain", "Market",
                "shrunken mean gain of IPOs listed in the previous 90 days",
                "How well other IPOs have been listing lately. Only earlier listings are used.",
                ("history",)),
    FeatureSpec("sector_recent_gain", "Sector",
                "shrunken mean gain of the last 10 listings in the sector",
                "Recent listing performance of the same sector. Only earlier listings are used.",
                ("sector", "history")),
    FeatureSpec("gmp_score", "Grey market", "asinh((100 × gmp / issue_price) / 20)",
                "GMP as a percentage of the issue price, on the same compressed scale as the "
                "target. When no GMP is given, the level implied by subscription demand is used.",
                ("gmp", "issue_price"), (SCENARIO_B,)),
    FeatureSpec("gmp_available", "Grey market", "1 if a GMP quote exists, otherwise 0",
                "Tells the network whether the GMP score is observed or implied.",
                ("gmp",), (SCENARIO_B,)),
    FeatureSpec("qib_demand", "Subscription", "ln(1 + qib_subscription)",
                "Institutional (QIB) demand on a log scale.",
                ("qib_subscription",), (SCENARIO_B,)),
    FeatureSpec("nii_demand", "Subscription", "ln(1 + nii_subscription)",
                "Non-institutional (NII or HNI) demand on a log scale.",
                ("nii_subscription",), (SCENARIO_B,)),
    FeatureSpec("retail_demand_score", "Subscription", "ln(1 + retail_subscription)",
                "Retail demand on a log scale.",
                ("retail_subscription",), (SCENARIO_B,)),
    FeatureSpec("institutional_demand_score", "Subscription",
                "(0.50 × qib_demand + 0.15 × nii_demand) / 0.65",
                "Combined demand of the two non-retail categories.",
                ("qib_subscription", "nii_subscription"), (SCENARIO_B,)),
    FeatureSpec("subscription_demand_score", "Subscription",
                "0.50 × qib_demand + 0.15 × nii_demand + 0.35 × retail_demand_score",
                "Overall demand, weighted by the usual SEBI reservation of the issue.",
                ("qib_subscription", "nii_subscription", "retail_subscription"), (SCENARIO_B,)),
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("sector",)


def specs_for(scenario: str) -> list[FeatureSpec]:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Use one of {SCENARIOS}.")
    return [spec for spec in FEATURE_SPECS if scenario in spec.scenarios]


# --------------------------------------------------------------------- listing history
class ListingHistory:
    """Past listings, queried strictly before a given date."""

    def __init__(self, dates: np.ndarray, sectors: np.ndarray, gains: np.ndarray):
        order = np.argsort(dates, kind="stable")
        self.dates = dates[order]
        self.sectors = sectors[order]
        self.gains = np.clip(gains[order], *GAIN_CLIP)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> ListingHistory:
        known = frame.dropna(subset=["listing_date", "actual_listing_gain_pct"])
        return cls(
            known["listing_date"].to_numpy(dtype="datetime64[D]"),
            known["sector"].fillna("").to_numpy(dtype=object),
            known["actual_listing_gain_pct"].to_numpy(dtype=float),
        )

    def _past(self, as_of) -> int:
        return int(np.searchsorted(self.dates, np.datetime64(as_of, "D"), side="left"))

    def recent_gain(self, as_of) -> float:
        """Mean gain over the last 90 days, pulled towards the longer-run mean."""
        end = self._past(as_of)
        if end == 0:
            return float("nan")
        window_start = np.datetime64(as_of, "D") - np.timedelta64(RECENT_WINDOW_DAYS, "D")
        start = int(np.searchsorted(self.dates, window_start, side="left"))
        prior = self.gains[max(0, end - 100) : end].mean()
        window = self.gains[start:end]
        return float((window.sum() + SHRINKAGE * prior) / (len(window) + SHRINKAGE))

    def sector_gain(self, as_of, sector: str | None) -> float:
        """Mean gain of the last 10 listings in the sector, pulled to the recent mean."""
        overall = self.recent_gain(as_of)
        if np.isnan(overall):
            return overall
        end = self._past(as_of)
        window = self.gains[:end][self.sectors[:end] == sector][-SECTOR_WINDOW_COUNT:]
        return float((window.sum() + SHRINKAGE * overall) / (len(window) + SHRINKAGE))

    def snapshot(self) -> dict:
        """Context as of the day after the last known listing, stored with the model."""
        as_of = self.dates[-1] + np.timedelta64(1, "D")
        return {
            "as_of": str(self.dates[-1]),
            "recent_ipo_gain": self.recent_gain(as_of),
            "sector_recent_gain": {s: self.sector_gain(as_of, s) for s in SECTORS},
        }


def prediction_dates(frame: pd.DataFrame, scenario: str) -> pd.Series:
    """The moment each row is predicted. Nothing later may be used as an input."""
    fallback = frame["listing_date"] - pd.Timedelta(days=10)
    if scenario == SCENARIO_A:
        return frame["open_date"].fillna(fallback)
    return (frame["close_date"].fillna(frame["open_date"])).fillna(fallback)


# ------------------------------------------------------------------- feature formulas
def compress_gain(percent):
    """asinh(x / 20): close to linear for small moves, logarithmic for extreme ones."""
    return np.arcsinh(percent / GAIN_KNEE)


def expand_gain(compressed):
    """Exact inverse of compress_gain."""
    return np.sinh(compressed) * GAIN_KNEE


def signed_log(values: pd.Series) -> pd.Series:
    return np.sign(values) * np.log1p(values.abs())


def qib_including_anchor(qib_ex_anchor: float, anchor_share: float = 0.60) -> float:
    """Convert a published QIB multiple to the basis used in training.

    Most IPO sites quote QIB demand without the anchor portion. The training data counts
    anchor shares, which are bid for once. With the usual 60% anchor share:
    including = 0.4 × excluding + 0.6
    """
    return (1 - anchor_share) * qib_ex_anchor + anchor_share


def compute_features(
    frame: pd.DataFrame,
    scenario: str,
    recent_gain: pd.Series,
    sector_gain: pd.Series,
) -> pd.DataFrame:
    """Apply every formula that is allowed in the scenario."""
    names = [spec.name for spec in specs_for(scenario)]
    momentum, sentiment = frame["market_index_performance"], frame["market_sentiment"]
    if scenario == SCENARIO_B and "market_index_performance_at_close" in frame:
        momentum = frame["market_index_performance_at_close"].fillna(momentum)
        at_close = frame["market_sentiment_at_close"]
        sentiment = at_close.where(at_close.notna(), sentiment)

    out = pd.DataFrame(index=frame.index)
    out["log_issue_price"] = np.log(frame["issue_price"])
    out["log_issue_size"] = np.log(frame["issue_size_cr"])
    out["valuation_score"] = signed_log(frame["pe_ratio"])
    out["leverage_score"] = np.log1p(frame["debt_to_equity"].clip(lower=0))
    out["revenue_growth_score"] = np.tanh(frame["revenue_growth"] / 50)
    out["profitability_score"] = np.tanh(frame["profit_growth"] / 50)
    out["market_momentum"] = momentum
    out["market_sentiment_score"] = sentiment.map(SENTIMENT_SCORE).astype(float)
    out["recent_ipo_gain"] = recent_gain
    out["sector_recent_gain"] = sector_gain

    if scenario == SCENARIO_B:
        qib = np.log1p(frame["qib_subscription"])
        nii = np.log1p(frame["nii_subscription"])
        retail = np.log1p(frame["retail_subscription"])
        out["gmp_score"] = compress_gain(100 * frame["gmp"] / frame["issue_price"])
        out["gmp_available"] = frame["gmp"].notna().astype(float)
        out["qib_demand"] = qib
        out["nii_demand"] = nii
        out["retail_demand_score"] = retail
        out["institutional_demand_score"] = (QIB_WEIGHT * qib + NII_WEIGHT * nii) / (
            QIB_WEIGHT + NII_WEIGHT
        )
        out["subscription_demand_score"] = (
            QIB_WEIGHT * qib + NII_WEIGHT * nii + RETAIL_WEIGHT * retail
        )
    out = out[names].astype(float)
    out["sector"] = frame["sector"].astype(object)
    return out


def build_training_features(
    frame: pd.DataFrame, scenario: str, history: ListingHistory | None = None
) -> pd.DataFrame:
    """Features for historical rows, with listing history cut at each prediction date."""
    history = history or ListingHistory.from_frame(frame)
    dates = prediction_dates(frame, scenario)
    recent = pd.Series([history.recent_gain(d) for d in dates], index=frame.index, dtype=float)
    sector = pd.Series(
        [history.sector_gain(d, s) for d, s in zip(dates, frame["sector"], strict=True)],
        index=frame.index, dtype=float,
    )
    return compute_features(frame, scenario, recent, sector)


def build_inference_features(
    frame: pd.DataFrame, scenario: str, context: dict
) -> pd.DataFrame:
    """Features for new IPOs, using the listing context stored with the model."""
    recent = pd.Series(context["recent_ipo_gain"], index=frame.index, dtype=float)
    lookup = context["sector_recent_gain"]
    sector = frame["sector"].map(lambda s: lookup.get(s, context["recent_ipo_gain"])).astype(float)
    return compute_features(frame, scenario, recent, sector)


def issue_size_category(issue_size_cr: pd.Series) -> pd.Series:
    """Issue size bucket used in the analytics pages."""
    edges = [-np.inf, *SIZE_BOUNDS_CR, np.inf]
    return pd.cut(issue_size_cr, edges, labels=SIZE_LABELS, right=False)


def add_date_features(frame: pd.DataFrame, column: str = "listing_date") -> pd.DataFrame:
    """Calendar fields for trend analysis. They are not model inputs."""
    out = frame.copy()
    out["listing_year"] = out[column].dt.year
    out["listing_quarter"] = out[column].dt.quarter
    out["listing_month"] = out[column].dt.to_period("M").astype(str)
    return out
