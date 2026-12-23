"""Download the pinned sources and build datasets/processed/ipo_real.csv.

Usage:
    python scripts/prepare_data.py                 # download if needed, then build
    python scripts/prepare_data.py --offline       # use files already in datasets/raw
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROCESSED_DIR, RAW_DIR, REAL_DATASET  # noqa: E402
from src.data.ingestion import build_real_dataset, download_sources  # noqa: E402
from src.data.validation import clean_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="do not download anything")
    parser.add_argument("--audit", action="store_true", help="also download the audit files")
    parser.add_argument("--update-lock", action="store_true", help="accept new checksums")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.offline:
        download_sources(RAW_DIR, include_audit=args.audit, update_lock=args.update_lock)
    dataset, report = build_real_dataset(RAW_DIR)
    dataset, validation = clean_dataset(dataset)
    report["validation"] = validation.to_dict(max_issues=50)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(REAL_DATASET, index=False, date_format="%Y-%m-%d")
    (PROCESSED_DIR / "build_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"Wrote {len(dataset)} real IPO records to {REAL_DATASET.name}")
    print(f"Listings from {report['first_listing']} to {report['last_listing']}")


if __name__ == "__main__":
    main()
