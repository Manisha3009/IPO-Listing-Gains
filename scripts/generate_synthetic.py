"""Create datasets/sample/ipo_sample_synthetic.csv.

Every row is artificial. Names say so, ``is_synthetic`` is true and ``data_source`` is
"synthetic". The file exists for tests, for upload demonstrations and to show the full
23-column format. It must never be used to judge the model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SECTORS, SYNTHETIC_DATASET  # noqa: E402
from src.data.validation import CANONICAL_COLUMNS, normalise_columns  # noqa: E402


def generate(rows: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    opened = pd.Timestamp("2022-01-03") + pd.to_timedelta(
        np.sort(rng.integers(0, 365 * 4 + 300, rows)), unit="D"
    )
    opened = pd.DatetimeIndex([d + pd.offsets.BusinessDay(0) for d in opened])
    closed = opened + pd.offsets.BusinessDay(2)
    listed = closed + pd.offsets.BusinessDay(3)
    demand = rng.normal(2.4, 1.1, rows).clip(0.05)
    price = rng.integers(40, 1200, rows).astype(float)
    size = np.exp(rng.normal(6.4, 0.9, rows)).round(2)
    fresh_share = rng.uniform(0, 1, rows)
    market = rng.normal(0.8, 4.0, rows).round(2)
    gmp_pct = 9 * demand - 9 + rng.normal(0, 7, rows)
    gain = 0.85 * gmp_pct + 0.4 * market + rng.normal(0, 9, rows)
    gain = np.clip(gain, -45, 160)
    listing_price = (price * (1 + gain / 100)).round(2)
    sentiment = np.select([market > 2, market < -2], ["Bullish", "Bearish"], "Neutral")
    qib = np.expm1(demand + rng.normal(0.4, 0.5, rows)).clip(0).round(2)
    nii = np.expm1(demand + rng.normal(0.2, 0.7, rows)).clip(0).round(2)
    retail = np.expm1(0.7 * demand + rng.normal(0, 0.4, rows)).clip(0).round(2)

    frame = pd.DataFrame(
        {
            "company_name": [f"Synthetic Company {i + 1:03d}" for i in range(rows)],
            "symbol": [f"SYN{i + 1:03d}" for i in range(rows)],
            "sector": rng.choice(SECTORS, rows),
            "ipo_type": rng.choice(["Mainboard", "SME"], rows, p=[0.8, 0.2]),
            "issue_price": price,
            "issue_size_cr": size,
            "fresh_issue_cr": (size * fresh_share).round(2),
            "ofs_cr": (size * (1 - fresh_share)).round(2),
            "gmp": (price * gmp_pct / 100).round(1),
            "qib_subscription": qib,
            "nii_subscription": nii,
            "retail_subscription": retail,
            "employee_subscription": np.expm1(rng.normal(1.0, 0.5, rows)).clip(0).round(2),
            "total_subscription": (0.5 * qib + 0.15 * nii + 0.35 * retail).round(2),
            "pe_ratio": np.exp(rng.normal(3.4, 0.5, rows)).round(2),
            "revenue_growth": rng.normal(22, 18, rows).round(2),
            "profit_growth": rng.normal(28, 35, rows).round(2),
            "debt_to_equity": np.exp(rng.normal(-0.6, 0.8, rows)).round(2),
            "market_sentiment": sentiment,
            "market_index_performance": market,
            "listing_date": listed,
            "actual_listing_price": listing_price,
            "actual_listing_gain_pct": ((listing_price / price - 1) * 100).round(4),
            "open_date": opened,
            "close_date": closed,
            "close_date_estimated": False,
            "gmp_as_of": listed - pd.offsets.BusinessDay(1),
            "gmp_source": "synthetic",
            "subscription_as_of": closed,
            "market_index_performance_at_close": market,
            "market_sentiment_at_close": sentiment,
            "listing_close_price": (listing_price * rng.normal(1.0, 0.05, rows)).round(2),
            "data_source": "synthetic",
            "is_synthetic": True,
        }
    )
    return normalise_columns(frame)[CANONICAL_COLUMNS]


if __name__ == "__main__":
    SYNTHETIC_DATASET.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(SYNTHETIC_DATASET, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {SYNTHETIC_DATASET}")
