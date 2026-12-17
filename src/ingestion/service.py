"""Periodic multi-source crawl, canonicalization, and Kafka publishing service."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from src.config import settings
from src.ingestion.adapters import ApifyTokenPool, SourceAdapter, build_adapter
from src.ingestion.archive import JsonlArchiveWriter
from src.ingestion.brand_queries import apply_brand_queries_to_config, load_active_brand_queries
from src.ingestion.contracts import InvalidRecord, normalize_record
from src.ingestion.publisher import KafkaPublisher

logger = logging.getLogger("ingestion")


def _preview_text(text: str, max_len: int = 160) -> str:
    """Return a single-line truncated preview of crawled text for logs."""
    compact = " ".join(str(text or "").split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _resolve_dynamic_config(configuration: Mapping[str, Any]) -> Dict[str, Any]:
    if not configuration.get("use_brand_registry"):
        return dict(configuration)
    query_mode = str(configuration.get("query_mode", "brand_name"))
    max_queries = int(configuration.get("max_brand_queries", 0))
    try:
        queries = load_active_brand_queries(query_mode=query_mode, max_queries=max_queries)
        logger.info(
            "Loaded %d dynamic brand queries (mode=%s) for source %s",
            len(queries),
            query_mode,
            configuration.get("name"),
        )
        return apply_brand_queries_to_config(configuration, queries)
    except Exception as exc:
        logger.warning(
            "Could not load brand_registry queries for source %s (%s); using static config",
            configuration.get("name"),
            exc,
        )
        return dict(configuration)


def load_sources_from_file(
    path: str | Path,
    apify_token: str | None = None,
    *,
    apify_tokens: Sequence[str] | None = None,
) -> list[tuple[SourceAdapter, int]]:
    """Read ingestion source definitions from a JSON file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Ingestion sources config file not found: {config_path}")
    raw_config = config_path.read_text(encoding="utf-8")
    return load_sources(
        raw_config,
        apify_token=apify_token,
        apify_tokens=apify_tokens,
    )


def resolve_sources_config(
    sources_file: str | Path | None,
    sources_json: str | None = None,
    apify_token: str | None = None,
    *,
    apify_tokens: Sequence[str] | None = None,
) -> list[tuple[SourceAdapter, int]]:
    """Load sources from ``INGESTION_SOURCES_FILE`` with optional inline JSON fallback."""
    if sources_file:
        path = Path(sources_file)
        if path.is_file():
            logger.info("Loading ingestion sources from %s", path)
            return load_sources_from_file(
                path, apify_token=apify_token, apify_tokens=apify_tokens
            )
        if not (sources_json and sources_json.strip()):
            raise FileNotFoundError(f"Ingestion sources config file not found: {path}")
        logger.warning(
            "Ingestion sources file %s not found; falling back to INGESTION_SOURCES_JSON",
            path,
        )

    if sources_json and sources_json.strip():
        logger.warning(
            "Using inline INGESTION_SOURCES_JSON; prefer INGESTION_SOURCES_FILE (JSON config file)"
        )
        return load_sources(
            sources_json, apify_token=apify_token, apify_tokens=apify_tokens
        )
    return []


def load_sources(
    raw_config: str,
    apify_token: str | None = None,
    *,
    apify_tokens: Sequence[str] | None = None,
) -> list[tuple[SourceAdapter, int]]:
    try:
        configurations = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ingestion sources config is invalid JSON: {exc}") from exc
    if not isinstance(configurations, list):
        raise ValueError("Ingestion sources config must be a JSON array")

    tokens = list(apify_tokens or ())
    if apify_token and apify_token not in tokens:
        tokens.append(apify_token)
    shared_pool = (
        ApifyTokenPool(
            tokens,
            rate_limit_cooldown_seconds=settings.apify_rate_limit_cooldown_seconds,
            webhook_url=settings.alert_webhook_url,
        )
        if tokens
        else None
    )

    sources = []
    seen_names: set[str] = set()
    for configuration in configurations:
        if not isinstance(configuration, dict):
            raise ValueError("Each ingestion source must be a JSON object")
        if configuration.get("enabled", True) is False:
            logger.info("Skipping disabled ingestion source: %s", configuration.get("name"))
            continue
        resolved = _resolve_dynamic_config(configuration)
        adapter = build_adapter(
            resolved,
            apify_token=apify_token,
            apify_token_pool=shared_pool,
        )
        if configuration.get("use_brand_registry"):
            # Keep a lightweight refresh hook so run_forever picks up new/disabled DB brands.
            base_cfg = dict(configuration)

            def _refresh(target=adapter, cfg=base_cfg) -> None:
                updated_cfg = _resolve_dynamic_config(cfg)
                if hasattr(target, "queries") and "queries" in updated_cfg:
                    target.queries = tuple(updated_cfg["queries"])
                if hasattr(target, "actor_input") and "actor_input" in updated_cfg:
                    target.actor_input = dict(updated_cfg["actor_input"])

            setattr(adapter, "_refresh_brand_queries", _refresh)
        if configuration.get("archive_dir"):
            setattr(
                adapter,
                "_archive_writer",
                JsonlArchiveWriter(
                    configuration["archive_dir"],
                    mode=str(configuration.get("archive_mode", settings.ingestion_archive_mode)),
                ),
            )
        if adapter.name in seen_names:
            raise ValueError(f"Duplicate ingestion source name: {adapter.name}")
        seen_names.add(adapter.name)
        interval = int(configuration.get("interval_seconds", 0))
        if interval < 0:
            raise ValueError(f"Source {adapter.name!r} interval_seconds must be non-negative")
        logger.info(
            "Registered ingestion source name=%s type=%s platform=%s interval=%ds archive=%s",
            adapter.name,
            configuration.get("type"),
            adapter.platform,
            interval,
            configuration.get("archive_dir") or "-",
        )
        sources.append((adapter, interval))
    return sources


class IngestionService:
    def __init__(
        self,
        *,
        sources: list[tuple[SourceAdapter, int]],
        publisher: KafkaPublisher,
        raw_topic: str = "raw_mentions",
        dead_letter_topic: str = "dead_letter",
        archive: JsonlArchiveWriter | None = None,
    ):
        self.sources = sources
        self.publisher = publisher
        self.raw_topic = raw_topic
        self.dead_letter_topic = dead_letter_topic
        self.archive = archive
        self.stop_event = threading.Event()

    def stop(self, *_: Any) -> None:
        self.stop_event.set()

    def run_source_once(self, adapter: SourceAdapter) -> Dict[str, int]:
        stats = {"fetched": 0, "published": 0, "spooled": 0, "archived": 0, "invalid": 0}
        archive_writer = getattr(adapter, "_archive_writer", None) or self.archive
        t0 = time.monotonic()
        logger.info("[%s] Poll cycle started (platform=%s)", adapter.name, adapter.platform)
        flushed = self.publisher.flush_spool()
        if flushed:
            logger.info("[%s] Flushed %d pending messages from SQLite spool", adapter.name, flushed)
        try:
            records = adapter.fetch_records()
            for raw in records:
                stats["fetched"] += 1
                try:
                    if raw.get("__ingestion_error__"):
                        raise InvalidRecord(str(raw["__ingestion_error__"]))
                    message = normalize_record(
                        raw,
                        source_name=adapter.name,
                        platform=adapter.platform,
                    )
                    if archive_writer is not None:
                        try:
                            archive_writer.write(
                                adapter.name,
                                normalized=message,
                                raw=raw,
                            )
                            stats["archived"] += 1
                        except Exception:
                            logger.exception(
                                "[%s] Failed to archive post_id=%s; continuing Kafka publish",
                                adapter.name,
                                message["post_id"],
                            )
                    sent = self.publisher.publish(self.raw_topic, message["post_id"], message)
                    status = "published" if sent else "spooled"
                    stats[status] += 1
                    logger.info(
                        "[%s] %s post_id=%s platform=%s author=%s created_at=%s url=%s text=%r",
                        adapter.name,
                        status,
                        message["post_id"],
                        message["platform"],
                        message.get("author_name") or message.get("author_id") or "-",
                        message["created_at"],
                        message.get("url") or "-",
                        _preview_text(message["text"]),
                    )
                except (InvalidRecord, TypeError, ValueError) as exc:
                    stats["invalid"] += 1
                    dead_letter = {
                        "source": {"adapter": adapter.name},
                        "error": str(exc),
                        "failed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        "raw": dict(raw) if isinstance(raw, Mapping) else repr(raw),
                    }
                    record_id = str(raw.get("id", raw.get("post_id", stats["fetched"]))) if isinstance(raw, Mapping) else str(stats["fetched"])
                    self.publisher.publish(self.dead_letter_topic, f"{adapter.name}:{record_id}", dead_letter)
                    logger.warning(
                        "[%s] invalid record_id=%s -> %s: %s",
                        adapter.name,
                        record_id,
                        self.dead_letter_topic,
                        exc,
                    )
        except Exception:
            logger.exception("Source %s failed; other configured sources will continue", adapter.name)
        logger.info("[%s] Poll cycle finished in %.2fs: %s", adapter.name, time.monotonic() - t0, stats)
        return stats

    def run_forever(self) -> None:
        if not self.sources:
            logger.warning("No ingestion sources configured; service is idle")
            while not self.stop_event.is_set():
                self.publisher.flush_spool()
                self.stop_event.wait(timeout=1.0)
            return

        logger.info(
            "Ingestion service running %d source(s) sequentially and continuously",
            len(self.sources),
        )
        cycle = 0
        while not self.stop_event.is_set():
            cycle += 1
            logger.info("=== Starting sequential ingestion cycle #%d ===", cycle)
            for adapter, interval in self.sources:
                if self.stop_event.is_set():
                    break
                refresh = getattr(adapter, "_refresh_brand_queries", None)
                if callable(refresh):
                    refresh()
                self.run_source_once(adapter)
                if interval > 0 and not self.stop_event.is_set():
                    logger.info("[%s] Waiting %ds before next step", adapter.name, interval)
                    self.stop_event.wait(timeout=interval)
            self.publisher.flush_spool()
        logger.info("Ingestion service stopping; flushing pending Kafka messages")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run periodic multi-source ingestion and publish to Kafka."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to ingestion sources JSON file (overrides INGESTION_SOURCES_FILE)",
    )
    parser.add_argument(
        "--archive-dir",
        default=None,
        help="Directory to archive crawled JSONL files (overrides INGESTION_ARCHIVE_DIR)",
    )
    parser.add_argument(
        "--archive-mode",
        choices=["normalized", "raw"],
        default=None,
        help="Archive format: normalized (default) or raw",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run each configured source once and exit",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Keep kafka-python transport logs quiet so ingestion source/record logs stay readable.
    logging.getLogger("kafka").setLevel(logging.WARNING)
    sources = resolve_sources_config(
        args.config or settings.ingestion_sources_file,
        None if args.config else settings.ingestion_sources_json,
        settings.apify_api_token,
        apify_tokens=settings.apify_api_tokens,
    )
    archive_dir = args.archive_dir if args.archive_dir is not None else settings.ingestion_archive_dir
    archive_mode = args.archive_mode or settings.ingestion_archive_mode
    archive = JsonlArchiveWriter(archive_dir, mode=archive_mode) if archive_dir else None
    if archive is not None:
        logger.info("Archiving crawled records to %s (mode=%s)", archive.base_dir, archive.mode)

    publisher = KafkaPublisher(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        spool_path=settings.ingestion_spool_path,
        retries=settings.ingestion_kafka_retries,
        retry_backoff_seconds=settings.ingestion_kafka_retry_backoff_seconds,
    )
    service = IngestionService(
        sources=sources,
        publisher=publisher,
        raw_topic=settings.kafka_raw_topic,
        dead_letter_topic=settings.kafka_dead_letter_topic,
        archive=archive,
    )
    signal.signal(signal.SIGINT, service.stop)
    signal.signal(signal.SIGTERM, service.stop)
    try:
        if args.once:
            for adapter, _ in sources:
                service.run_source_once(adapter)
        else:
            service.run_forever()
    finally:
        publisher.close()


if __name__ == "__main__":
    main()
