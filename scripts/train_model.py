"""Train both scenarios, evaluate them on the held-out period and save a model version.

Usage:
    python scripts/train_model.py                              # real data
    python scripts/train_model.py --dataset synthetic --version demo --no-activate
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import REAL_DATASET, SYNTHETIC_DATASET, SplitConfig, TrainConfig  # noqa: E402
from src.data.ingestion import load_dataset  # noqa: E402
from src.inference.predict import activate_version  # noqa: E402
from src.training.pipeline import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("real", "synthetic"), default="real")
    parser.add_argument("--version", default=None, help="name of the model version")
    parser.add_argument("--train-end", default=SplitConfig.train_end)
    parser.add_argument("--val-end", default=SplitConfig.val_end)
    parser.add_argument("--no-walk-forward", action="store_true")
    parser.add_argument("--no-activate", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    path = REAL_DATASET if args.dataset == "real" else SYNTHETIC_DATASET
    if not path.exists():
        parser.error(f"{path} not found. Run: python scripts/prepare_data.py")
    frame = load_dataset(path)
    version = args.version or datetime.now(UTC).strftime("v%Y%m%d%H%M%S")
    config = TrainConfig(split=SplitConfig(args.train_end, args.val_end))
    years = None if args.no_walk_forward or args.dataset == "synthetic" else (2018, 2026)
    summary = run_training(frame, version, args.dataset, config, walk_forward_years=years)
    if not args.no_activate:
        activate_version(version)
    print(f"\nModel version {version} ({args.dataset} data)")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
