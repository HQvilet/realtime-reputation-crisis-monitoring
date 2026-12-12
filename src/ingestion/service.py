"""Periodic multi-source crawl, canonicalization, and Kafka publishing service."""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Sequence

from src.config import settings
from src.ingestion.adapters import ApifyTokenPool, SourceAdapter, build_adapter
from src.ingestion.contracts import InvalidRecord, normalize_record
from src.ingestion.publisher import KafkaPublisher

logger = logging.getLogger("ingestion")


def load_sources(
    raw_config: str,
    apify_token: str | None = None,
    *,
    apify_tokens: Sequence[str] | None = None,
) -> list[tuple[SourceAdapter, int]]:
    try:
        configurations = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ValueError(f"INGESTION_SOURCES_JSON is invalid JSON: {exc}") from exc
    if not isinstance(configurations, list):
        raise ValueError("INGESTION_SOURCES_JSON must be a JSON array")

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
        adapter = build_adapter(
            configuration,
            apify_token=apify_token,
            apify_token_pool=shared_pool,
        )
        if adapter.name in seen_names:
            raise ValueError(f"Duplicate ingestion source name: {adapter.name}")
        seen_names.add(adapter.name)
        interval = int(configuration.get("interval_seconds", 900))
        if interval < 1:
            raise ValueError(f"Source {adapter.name!r} interval_seconds must be positive")
        sources.append((adapter, interval))
    return sources


class IngestionService:
    def __init__(
        self, *, sources: list[tuple[SourceAdapter, int]], publisher: KafkaPublisher,
        raw_topic: str = "raw_mentions", dead_letter_topic: str = "dead_letter",
    ):
        self.sources = sources
        self.publisher = publisher
        self.raw_topic = raw_topic
        self.dead_letter_topic = dead_letter_topic
        self.stop_event = threading.Event()

    def stop(self, *_: Any) -> None:
        self.stop_event.set()

    def run_source_once(self, adapter: SourceAdapter) -> Dict[str, int]:
        stats = {"fetched": 0, "published": 0, "spooled": 0, "invalid": 0}
        self.publisher.flush_spool()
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
                        brand_query=adapter.brand_query,
                    )
                    sent = self.publisher.publish(self.raw_topic, message["post_id"], message)
                    stats["published" if sent else "spooled"] += 1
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
        except Exception:
            logger.exception("Source %s failed; other configured sources will continue", adapter.name)
        logger.info("Source %s batch: %s", adapter.name, stats)
        return stats

    def run_forever(self) -> None:
        next_run = {adapter.name: 0.0 for adapter, _ in self.sources}
        intervals = {adapter.name: interval for adapter, interval in self.sources}
        adapters = {adapter.name: adapter for adapter, _ in self.sources}
        if not adapters:
            logger.warning("No ingestion sources configured; service is idle")
        while not self.stop_event.is_set():
            now = time.monotonic()
            for name, adapter in adapters.items():
                if self.stop_event.is_set():
                    break
                if now >= next_run[name]:
                    self.run_source_once(adapter)
                    next_run[name] = time.monotonic() + intervals[name]
            self.publisher.flush_spool()
            self.stop_event.wait(timeout=min(1.0, max(0.1, min(intervals.values(), default=1))))
        logger.info("Ingestion service stopping; flushing pending Kafka messages")


def main() -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    sources = load_sources(
        settings.ingestion_sources_json,
        settings.apify_api_token,
        apify_tokens=settings.apify_api_tokens,
    )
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
    )
    signal.signal(signal.SIGINT, service.stop)
    signal.signal(signal.SIGTERM, service.stop)
    try:
        service.run_forever()
    finally:
        publisher.close()


if __name__ == "__main__":
    main()
