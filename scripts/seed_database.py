"""Load the processed dataset into the database named by DATABASE_URL.

Usage:
    python scripts/seed_database.py            # add missing rows
    python scripts/seed_database.py --replace  # delete all IPO rows first
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import get_settings  # noqa: E402
from database.connection import Database  # noqa: E402
from database.seed import choose_dataset, insert_ipos  # noqa: E402
from src.data.ingestion import load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    database = Database(get_settings().database_url)
    database.create_tables()
    path = choose_dataset()
    count = insert_ipos(database, load_dataset(path), replace=args.replace)
    print(f"Inserted {count} records from {path.name}")


if __name__ == "__main__":
    main()
