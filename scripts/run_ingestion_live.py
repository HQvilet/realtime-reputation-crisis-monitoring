"""Run live ingestion using configs/ingestion_sources.json (Apify / configured sources).

Examples:
    python scripts/run_ingestion_live.py --once
    python scripts/run_ingestion_live.py --config configs/ingestion_sources.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.service import main as ingestion_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run live multi-source ingestion from a JSON config file."
    )
    parser.add_argument(
        "--config",
        default="configs/ingestion_sources.json",
        help="Path to ingestion sources JSON config (default: configs/ingestion_sources.json).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single poll cycle for each enabled source and exit.",
    )
    parser.add_argument(
        "--archive-dir",
        default=None,
        help="Optional override directory to archive crawled records as JSONL.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    argv = ["--config", args.config]
    if args.once:
        argv.append("--once")
    if args.archive_dir:
        argv.extend(["--archive-dir", args.archive_dir])
    return ingestion_main(argv)


if __name__ == "__main__":
    sys.exit(main())
