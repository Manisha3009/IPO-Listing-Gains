"""Reading files, joining sources and the trust test for GMP."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.data import ingestion
from src.data.ingestion import classify_sentiment, index_context, normalise_name, read_table


def test_company_names_reduce_to_the_same_key():
    assert normalise_name("Swiggy Ltd.") == normalise_name("SWIGGY LIMITED") == "swiggy"
    assert normalise_name("Dixon Technologies (India) Ltd.") == "dixontechnologies"
    assert normalise_name("M & B Engineering Ltd") == normalise_name("M&B Engineering")


def test_csv_and_excel_give_the_same_table(tmp_path, synthetic):
    part = synthetic.head(5)
    part.to_csv(tmp_path / "a.csv", index=False)
    part.to_excel(tmp_path / "a.xlsx", index=False)
    from_csv = read_table(tmp_path / "a.csv")
    from_excel = read_table((tmp_path / "a.xlsx").read_bytes(), "a.xlsx")
    assert from_csv["company_name"].tolist() == from_excel["company_name"].tolist()
    np.testing.assert_allclose(from_csv["issue_price"], from_excel["issue_price"])


def test_unsupported_file_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        read_table(b"data", "notes.txt")


def _write_index(folder, name, start, closes):
    dates = pd.bdate_range(start, periods=len(closes))
    pd.DataFrame({"Date": dates, "Close": closes}).to_parquet(folder / name)
    return dates


def test_index_context_never_uses_a_later_close(tmp_path):
    closes = np.linspace(100, 160, 300)
    dates = _write_index(tmp_path, "nifty_50.parquet", "2020-01-01", closes)
    _write_index(tmp_path, "sensex.parquet", "2010-01-01", np.linspace(50, 60, 300))
    as_of = pd.Series([dates[200]])
    before = index_context(as_of, tmp_path)
    crashed = closes.copy()
    crashed[201:] = 1.0  # change only the future
    _write_index(tmp_path, "nifty_50.parquet", "2020-01-01", crashed)
    after = index_context(as_of, tmp_path)
    pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize(
    ("change", "gap", "expected"),
    [(3, 0.01, "Bullish"), (-3, -0.01, "Bearish"), (3, -0.01, "Neutral"), (0.5, 0.01, "Neutral")],
)
def test_sentiment_rule(change, gap, expected):
    assert classify_sentiment(change, gap) == expected


@pytest.fixture
def gmp_sources(tmp_path):
    pd.DataFrame(
        {"company": ["Alpha Limited"], "issue_price_inr": [100], "gmp_inr": [30]}
    ).to_csv(tmp_path / "paisatools_gmp.csv", index=False)
    pd.DataFrame(
        {"name": ["Alpha", "Beta", "Delta"], "issue_price": [100, 200, 999],
         "final_gmp": [10, 40, 50]}
    ).to_csv(tmp_path / "gmptoday_accuracy.csv", index=False)
    pd.DataFrame(
        {"company": ["GammaIPO", "EpsilonIPO"], "issue_price": [50, 60],
         "gmp_day5_pct": [20, 20], "issue_size_cr": [500, 100]}
    ).to_csv(tmp_path / "gmp_fundamentals_2022_2026.csv", index=False)
    return tmp_path


def test_gmp_trust_test(gmp_sources):
    frame = pd.DataFrame(
        {"key": ["alpha", "beta", "gamma", "delta", "epsilon"],
         "listing_date": pd.to_datetime(["2025-05-05"] * 5),
         "issue_price": [100.0, 200.0, 50.0, 300.0, 60.0],
         "issue_size_cr": [900.0, 900.0, 505.0, 900.0, 900.0]}
    )
    result = ingestion._attach_gmp(frame, gmp_sources).set_index("key")
    assert result.loc["alpha", ["gmp", "gmp_source"]].tolist() == [30, "paisatools"]
    assert result.loc["beta", ["gmp", "gmp_source"]].tolist() == [40, "gmptoday"]
    assert result.loc["gamma", "gmp"] == 10  # percentage column converted to rupees
    assert pd.isna(result.loc["delta", "gmp"])  # issue price does not match
    assert pd.isna(result.loc["epsilon", "gmp"])  # issue size does not match
    assert (result["gmp_as_of"].dropna() < pd.Timestamp("2025-05-05")).all()


def test_changed_upstream_file_is_rejected(tmp_path, monkeypatch):
    import requests

    class Response:
        status_code = 200
        content = b"tampered"

    config = {
        "base_url": "https://example.invalid",
        "sources": [{"id": "x", "repo": "a/b", "commit": "c", "path": "p", "file": "x.csv"}],
    }
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"x": hashlib.sha256(b"original").hexdigest()}))
    monkeypatch.setattr(ingestion, "load_source_config", lambda: config)
    monkeypatch.setattr(ingestion, "LOCK_FILE", lock)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ingestion.download_sources(tmp_path / "raw")
    assert not (tmp_path / "raw" / "x.csv").exists()
