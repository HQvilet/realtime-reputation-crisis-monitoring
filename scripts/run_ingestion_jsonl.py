"""Test-run the ingestion pipeline from a local JSONL file into Kafka (raw_mentions).

Examples:
    python scripts/run_ingestion_jsonl.py --input data/samples/llm_synthetic_posts.jsonl --reset-offset
    python scripts/run_ingestion_jsonl.py --input data/samples/bkai_enriched_posts.jsonl --limit 100 --reset-offset
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.service import main as ingestion_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one-shot JSONL ingestion into Kafka raw_mentions."
    )
    parser.add_argument(
        "--input",
        default="data/samples/llm_synthetic_posts.jsonl",
        help="Path to input JSONL file (default: data/samples/llm_synthetic_posts.jsonl).",
    )
    parser.add_argument(
        "--name",
        default="jsonl-test-source",
        help="Logical source name attached to Kafka messages.",
    )
    parser.add_argument(
        "--platform",
        default="facebook",
        help="Fallback platform when a JSONL line omits 'platform'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of lines to ingest (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--reset-offset",
        action="store_true",
        help="Delete existing .offset.json checkpoint so the file is read from line 1.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT_DIR / input_path
    if not input_path.is_file():
        print(f"Input JSONL file not found: {input_path}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="ingestion_test_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        target_jsonl = input_path

        if args.limit is not None and args.limit > 0:
            sliced = tmp_root / f"slice_{args.limit}_{input_path.name}"
            written = 0
            with input_path.open("r", encoding="utf-8") as src, sliced.open("w", encoding="utf-8") as dst:
                for line in src:
                    if not line.strip():
                        continue
                    dst.write(line)
                    written += 1
                    if written >= args.limit:
                        break
            target_jsonl = sliced
            print(f"Prepared slice with {written} records: {target_jsonl}")
        elif args.reset_offset:
            offset_file = input_path.with_suffix(input_path.suffix + ".offset.json")
            if offset_file.exists():
                offset_file.unlink()
                print(f"Removed checkpoint offset: {offset_file}")

        cfg_path = tmp_root / "sources.json"
        cfg_payload = [
            {
                "name": args.name,
                "type": "jsonl",
                "platform": args.platform,
                "path": str(target_jsonl),
                "interval_seconds": 0,
                "enabled": True,
            }
        ]
        cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return ingestion_main(["--config", str(cfg_path), "--once"])


if __name__ == "__main__":
    sys.exit(main())
