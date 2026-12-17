"""CLI entrypoint for the NER + LLM automatic brand discovery & enrichment worker."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Optional, Sequence

from src.config.settings import Settings
from src.enrichment.pipeline import AutoBrandDiscoveryPipeline
from src.storage.repositories import BrandCandidateRepository

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-discover and enrich monitored brands using NER + LLM."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--once",
        action="store_true",
        help="Enrich pending brand_candidates from PostgreSQL once and exit.",
    )
    mode.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuously, polling brand_candidates on an interval.",
    )
    mode.add_argument(
        "--from-text",
        type=str,
        help="Run NER + LLM discovery directly on an input text string.",
    )
    mode.add_argument(
        "--list-pending",
        action="store_true",
        help="List candidates currently in brand_candidates.",
    )
    mode.add_argument(
        "--approve",
        type=str,
        metavar="NORMALIZED_NAME",
        help="Approve an enriched candidate and upsert it into brand_registry.",
    )
    mode.add_argument(
        "--reject",
        type=str,
        metavar="NORMALIZED_NAME",
        help="Reject a candidate in brand_candidates.",
    )

    parser.add_argument("--limit", type=int, default=20, help="Max candidates per batch.")
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Polling interval in seconds for --daemon mode (default: 300).",
    )
    parser.add_argument(
        "--min-mentions",
        type=int,
        default=None,
        help="Override BRAND_DISCOVERY_MIN_MENTIONS.",
    )
    parser.add_argument(
        "--min-posts",
        type=int,
        default=None,
        help="Override BRAND_DISCOVERY_MIN_POSTS.",
    )
    parser.add_argument(
        "--status",
        type=str,
        default="ALL",
        help="Status filter for --list-pending (default: ALL).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --from-text, print NER + LLM output without writing to PostgreSQL.",
    )
    parser.add_argument(
        "--auto-register",
        action="store_true",
        help="With --from-text, auto-register high-confidence brands into brand_registry.",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default="Rejected via CLI",
        help="Rejection reason for --reject.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    settings = Settings.from_environment()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    pipeline = AutoBrandDiscoveryPipeline(settings=settings)

    if args.list_pending:
        rows = BrandCandidateRepository.list_candidates(
            status=args.status, limit=args.limit
        )
        print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.approve:
        registered = pipeline.approve_candidate(args.approve)
        print(json.dumps({"approved": registered}, ensure_ascii=False, indent=2))
        return 0

    if args.reject:
        pipeline.reject_candidate(args.reject, reason=args.reason)
        print(
            json.dumps(
                {"rejected": args.reject.strip().lower(), "reason": args.reason},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.from_text:
        result = pipeline.discover_from_text(
            args.from_text,
            auto_register=args.auto_register,
            dry_run=args.dry_run,
            use_ner=settings.ner_enabled,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.once:
        summary = pipeline.run_once(
            limit=args.limit,
            min_mentions=args.min_mentions,
            min_posts=args.min_posts,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.daemon:
        logger.info(
            "Starting brand enrichment daemon (provider=%s, model=%s, interval=%ss)",
            settings.enrichment_llm_provider,
            settings.enrichment_llm_model,
            args.interval,
        )
        try:
            while True:
                summary = pipeline.run_once(
                    limit=args.limit,
                    min_mentions=args.min_mentions,
                    min_posts=args.min_posts,
                )
                if summary["processed"] or summary["errors"]:
                    logger.info("Enrichment cycle summary: %s", summary)
                time.sleep(max(5, args.interval))
        except KeyboardInterrupt:
            logger.info("Brand enrichment daemon stopped by user.")
            return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
