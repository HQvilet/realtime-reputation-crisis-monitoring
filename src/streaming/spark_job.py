"""Kafka-to-Postgres Structured Streaming job for entity linking."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from itertools import chain
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional

from src.config import settings

logger = logging.getLogger(__name__)

SPARK_KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0"
_linker = None


class InvalidStreamMessage(ValueError):
    """Raised when a Kafka value does not satisfy the canonical post contract."""


def _parse_utc_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise InvalidStreamMessage(f"Missing or invalid {field}")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise InvalidStreamMessage(f"Invalid {field}: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


# Column widths from configs/postgres/01_init_schema.sql. A longer value would make
# Postgres reject the whole bulk insert, so it is rejected up front (-> dead_letter).
FIELD_MAX_LENGTHS: Dict[str, int] = {
    "post_id": 128,
    "platform": 32,
    "author_id": 128,
    "author_name": 256,
    "lang": 10,
}


def _strip_nul(value: Any) -> Any:
    """Remove NUL characters recursively; Postgres TEXT/JSONB cannot store them."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {key: _strip_nul(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_strip_nul(item) for item in value]
    return value


def validate_field_lengths(payload: Mapping[str, Any]) -> Optional[str]:
    """Return an error message for the first over-long column, else ``None``."""
    for field, limit in FIELD_MAX_LENGTHS.items():
        value = payload.get(field)
        if isinstance(value, str) and len(value) > limit:
            return f"{field} exceeds {limit} characters"
    return None


def decode_raw_mention(raw_value: str | bytes) -> Dict[str, Any]:
    """Parse and validate a canonical raw_mentions Kafka message.

    NUL characters are stripped (not rejected) because they are harmless noise
    in scraped text but would otherwise poison the Postgres write.
    """
    try:
        payload = json.loads(raw_value)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidStreamMessage("Kafka value is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise InvalidStreamMessage("Kafka value must be a JSON object")
    payload = _strip_nul(payload)

    for field in ("post_id", "platform", "text"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise InvalidStreamMessage(f"Missing or invalid {field}")

    length_error = validate_field_lengths(payload)
    if length_error:
        raise InvalidStreamMessage(length_error)

    _parse_utc_timestamp(payload.get("created_at"), "created_at")
    _parse_utc_timestamp(payload.get("scraped_at"), "scraped_at")
    return payload


def _coerce_author_field(value: Any, *nested_keys: str) -> str | None:
    """Ensure author_id / author_name are plain strings even for legacy Kafka dicts."""
    if value is None or value == "":
        return None
    if isinstance(value, Mapping):
        for key in nested_keys:
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
            if isinstance(nested, (int, float)):
                return str(nested)
        return None
    text = str(value).strip()
    return text or None


def link_raw_mention(
    payload: Mapping[str, Any], linker: Any
) -> Dict[str, Any]:
    """Run the existing entity-linking pipeline and serialize one post result."""
    result = linker.link_entities(dict(payload))
    entity_links = []
    for target in result.target_records:
        mentions = [
            {
                "matched_mention": entity.matched_mention,
                "span": list(entity.span),
                "confidence": float(entity.link_confidence),
                "status": entity.status.value,
                "tier": entity.match_tier,
                "pattern_type": entity.pattern_type,
                "contextual_cues": entity.contextual_cues_found,
            }
            for entity in result.entities
            if entity.brand_id == target.brand_id
        ]
        entity_links.append(
            {
                "brand_id": target.brand_id,
                "canonical_name": target.canonical_name,
                "role": target.role,
                "target_text": target.target_text,
                "link_confidence": float(target.link_confidence),
                "is_multi_brand": bool(target.is_multi_brand),
                "all_mentioned_brands": target.all_mentioned_brands,
                "entity_details": mentions,
            }
        )

    return {
        "post_id": payload["post_id"],
        "platform": payload["platform"],
        "url": payload.get("url") or "",
        "text": payload["text"],
        "clean_text": result.normalized_text,
        "author_id": _coerce_author_field(payload.get("author_id"), "id", "userName", "username"),
        "author_name": _coerce_author_field(
            payload.get("author_name"), "name", "userName", "username", "id"
        ),
        "lang": payload.get("lang") or "vi",
        "created_at": payload["created_at"],
        "scraped_at": payload["scraped_at"],
        "is_truncated": bool(payload.get("is_truncated", False)),
        "entity_links_json": json.dumps(entity_links, ensure_ascii=False),
    }


def _get_linker():
    global _linker
    if _linker is None:
        from src.processing.entity_linker import MultilingualEntityLinker

        _linker = MultilingualEntityLinker()
    return _linker


_analyzer = None


def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        from src.processing.post_analysis import get_analyzer

        _analyzer = get_analyzer()
    return _analyzer


def _fetch_recent_posts_for_dedup(
    conn: Any, *, hours: int = 24, limit: int = 2000
) -> list[tuple[str, str]]:
    """Load recent ``(post_id, text)`` pairs for cross-batch MinHash lookback.

    Takes the *newest* ``limit`` posts inside the window (a campaign is most
    likely to echo recent posts), then returns them oldest-first so the earliest
    post of a cluster stays canonical.
    """
    if hours <= 0:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(hours=int(hours))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT post_id, body FROM (
                SELECT post_id,
                       scraped_at,
                       COALESCE(NULLIF(clean_text, ''), text) AS body
                FROM raw_posts
                WHERE scraped_at >= %s
                ORDER BY scraped_at DESC
                LIMIT %s
            ) AS recent
            ORDER BY scraped_at ASC;
            """,
            (cutoff, limit),
        )
        return [(str(row[0]), str(row[1])) for row in cur.fetchall() if row[1]]


def _load_partition_context(
    payloads: list[Dict[str, Any]],
) -> tuple[Dict[str, Any], list[tuple[str, str]]]:
    """Load prior snapshots, 14-day propagation baseline, and dedup history."""
    from src.scoring.propagation import (
        PropagationBaseline,
        compute_propagation_metrics,
        fetch_14d_propagation_baseline,
        fetch_latest_snapshots,
    )

    prior_snapshots: Dict[str, Any] = {}
    baseline = PropagationBaseline()
    reference_posts: list[tuple[str, str]] = []
    # Only snapshots strictly older than the one being scored count as "prior".
    # Otherwise a replayed micro-batch would see its own earlier write as the
    # previous snapshot and produce a different CRS the second time.
    scraped_by_post = {
        str(p.get("post_id") or ""): _parse_utc_timestamp(p["scraped_at"], "scraped_at")
        for p in payloads
    }

    try:
        import psycopg2

        conn = psycopg2.connect(_db_dsn())
        try:
            prior_snapshots = fetch_latest_snapshots(
                conn,
                [str(p.get("post_id") or "") for p in payloads],
                before=scraped_by_post,
            )
            baseline = fetch_14d_propagation_baseline(conn)
            if settings.duplicate_detection_enabled:
                reference_posts = _fetch_recent_posts_for_dedup(
                    conn, hours=settings.duplicate_lookback_hours
                )
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("Could not load historical context from Postgres (%s); using batch-only defaults", exc)

    propagation_by_post: Dict[str, Any] = {}
    for payload in payloads:
        pid = str(payload.get("post_id") or "")
        scraped_at = _parse_utc_timestamp(payload["scraped_at"], "scraped_at")
        created_at = _parse_utc_timestamp(payload["created_at"], "created_at")
        propagation_by_post[pid] = compute_propagation_metrics(
            likes=payload.get("likes"),
            comments=payload.get("comments"),
            shares=payload.get("shares"),
            scraped_at=scraped_at,
            created_at=created_at,
            prior=prior_snapshots.get(pid),
            baseline=baseline,
        )
    return propagation_by_post, reference_posts


def _row_without_links(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Minimal output row when entity linking itself fails."""
    return {
        "post_id": payload["post_id"],
        "platform": payload["platform"],
        "url": payload.get("url") or "",
        "text": payload["text"],
        "clean_text": payload["text"],
        "author_id": payload.get("author_id"),
        "author_name": payload.get("author_name"),
        "lang": payload.get("lang") or "vi",
        "created_at": payload["created_at"],
        "scraped_at": payload["scraped_at"],
        "is_truncated": bool(payload.get("is_truncated", False)),
        "entity_links_json": "[]",
    }


def _analyze_partition(pdf_iterator: Iterator[Any]) -> Iterator[Any]:
    """Link entities + run the Phase-B classifier for one Arrow partition.

    The linker and ONNX session stay in module scope, so both are loaded once
    per Python worker and reused across micro-batches.
    """
    import pandas as pd

    columns = [
        "post_id", "platform", "url", "text", "clean_text", "author_id",
        "author_name", "lang", "created_at", "scraped_at",
        "is_truncated", "entity_links_json", "text_analysis_json",
    ]
    analyzer = _get_analyzer() if settings.text_analysis_enabled else None
    # Reuse the analyzer's linker instead of loading a second NER model in the
    # same worker (the analyzer already owns one).
    linker = analyzer.linker if analyzer is not None else None
    if linker is None:
        linker = _get_linker()

    for frame in pdf_iterator:
        payloads = []
        for value in frame["value"].tolist():
            try:
                payloads.append(decode_raw_mention(value))
            except InvalidStreamMessage as exc:
                # Normally already routed to dead_letter by the Kafka filter;
                # never let one bad value abort the whole partition.
                logger.warning("Dropping undecodable message in partition: %s", exc)
        if analyzer is not None and payloads:
            propagation_by_post, reference_posts = _load_partition_context(payloads)
            scored_batch = analyzer.analyze_many(
                payloads,
                propagation_by_post=propagation_by_post,
                reference_posts=reference_posts,
            )
        else:
            scored_batch = [None] * len(payloads)
        rows = []
        for payload, scored in zip(payloads, scored_batch):
            if scored is not None:
                rows.append(scored.flat_row())
                continue
            logger.warning(
                "Text analysis failed for post %s; storing links only",
                payload.get("post_id"),
            )
            try:
                row = link_raw_mention(payload, linker)
            except Exception as exc:
                logger.warning(
                    "Entity linking failed for post %s (%s); storing without links",
                    payload.get("post_id"),
                    exc,
                )
                row = _row_without_links(payload)
            row["text_analysis_json"] = None
            rows.append(row)
        yield pd.DataFrame(rows, columns=columns)


def _output_schema():
    from pyspark.sql.types import (
        BooleanType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("post_id", StringType(), False),
            StructField("platform", StringType(), False),
            StructField("url", StringType(), False),
            StructField("text", StringType(), False),
            StructField("clean_text", StringType(), True),
            StructField("author_id", StringType(), True),
            StructField("author_name", StringType(), True),
            StructField("lang", StringType(), True),
            StructField("created_at", StringType(), False),
            StructField("scraped_at", StringType(), False),
            StructField("is_truncated", BooleanType(), False),
            StructField("entity_links_json", StringType(), False),
            StructField("text_analysis_json", StringType(), True),
        ]
    )


_UPSERT_RAW_POSTS = """
INSERT INTO raw_posts (
    post_id, platform, url, text, clean_text, author_id, author_name,
    lang, created_at, scraped_at, is_truncated
) VALUES %s
ON CONFLICT (post_id) DO UPDATE SET
    platform = EXCLUDED.platform,
    url = EXCLUDED.url,
    text = EXCLUDED.text,
    clean_text = EXCLUDED.clean_text,
    author_id = EXCLUDED.author_id,
    author_name = EXCLUDED.author_name,
    lang = EXCLUDED.lang,
    scraped_at = EXCLUDED.scraped_at,
    is_truncated = EXCLUDED.is_truncated;
"""

_UPSERT_POST_ENTITIES = """
INSERT INTO post_entities (
    post_id, brand_id, canonical_name, role, target_text,
    link_confidence, is_multi_brand, all_mentioned_brands, entity_details
) VALUES %s
ON CONFLICT (post_id, brand_id) DO UPDATE SET
    canonical_name = EXCLUDED.canonical_name,
    role = EXCLUDED.role,
    target_text = EXCLUDED.target_text,
    link_confidence = EXCLUDED.link_confidence,
    is_multi_brand = EXCLUDED.is_multi_brand,
    all_mentioned_brands = EXCLUDED.all_mentioned_brands,
    entity_details = EXCLUDED.entity_details,
    linked_at = NOW();
"""

_UPSERT_POSTS_SCORED = """
INSERT INTO posts_scored (
    post_id, brand_id, created_at, scored_at, lang, platform, url, role,
    link_confidence, neg_prob, anger_prob, disgust_prob, sentiment_label,
    topics, aspects, crisis_type, severity_topic, spam_prob, is_duplicate, cluster_id,
    crs, sentiment_probs, emotion_probs, crisis_probs, model_version
) VALUES %s
ON CONFLICT (post_id, brand_id, created_at) DO UPDATE SET
    scored_at = EXCLUDED.scored_at,
    role = EXCLUDED.role,
    link_confidence = EXCLUDED.link_confidence,
    neg_prob = EXCLUDED.neg_prob,
    anger_prob = EXCLUDED.anger_prob,
    disgust_prob = EXCLUDED.disgust_prob,
    sentiment_label = EXCLUDED.sentiment_label,
    topics = EXCLUDED.topics,
    aspects = EXCLUDED.aspects,
    crisis_type = EXCLUDED.crisis_type,
    severity_topic = EXCLUDED.severity_topic,
    spam_prob = EXCLUDED.spam_prob,
    is_duplicate = EXCLUDED.is_duplicate,
    cluster_id = EXCLUDED.cluster_id,
    crs = EXCLUDED.crs,
    sentiment_probs = EXCLUDED.sentiment_probs,
    emotion_probs = EXCLUDED.emotion_probs,
    crisis_probs = EXCLUDED.crisis_probs,
    model_version = EXCLUDED.model_version;
"""

_SCORED_TEMPLATE = (
    "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, "
    "%s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s)"
)


def _db_dsn() -> str:
    if settings.database_url:
        return settings.database_url
    return (
        f"host={settings.postgres_host} port={settings.postgres_port} "
        f"dbname={settings.postgres_db} user={settings.postgres_user} "
        f"password={settings.postgres_password}"
    )


def _scored_values(record: Mapping[str, Any], link: Mapping[str, Any], analysis: Mapping[str, Any]):
    """Build one ``posts_scored`` tuple for a (post, brand) pair.

    Prefers target-dependent per-brand analysis fields under
    ``analysis["brands"][brand_id]`` when available, falling back to post-level
    fields for backward compatibility.
    """
    brand_id = link["brand_id"]
    brand_score = (analysis.get("brands") or {}).get(brand_id) or {}

    def _pick(key: str, default: Any):
        if key in brand_score and brand_score[key] is not None:
            return brand_score[key]
        val = analysis.get(key)
        return default if val is None else val

    emotion_probs = _pick("emotion_probs", {})
    sentiment_probs = _pick("sentiment_probs", {})
    crisis_probs = _pick("crisis_probs", {})
    return (
        record["post_id"],
        brand_id,
        _parse_utc_timestamp(record["created_at"], "created_at"),
        datetime.now(timezone.utc),
        record["lang"] or "vi",
        record["platform"],
        record["url"],
        link.get("role", "primary"),
        float(link.get("link_confidence", 1.0)),
        float(_pick("neg_prob", 0.0)),
        float(emotion_probs.get("anger", 0.0)),
        float(emotion_probs.get("disgust", 0.0)),
        _pick("sentiment_label", "neutral"),
        json.dumps(_pick("topics", []), ensure_ascii=False),
        json.dumps(_pick("aspects", []), ensure_ascii=False),
        json.dumps(_pick("crisis_type", []), ensure_ascii=False),
        float(_pick("severity_topic", 0.0)),
        float(_pick("spam_prob", 0.0)),
        bool(analysis.get("is_duplicate", False)),
        analysis.get("cluster_id"),
        float(brand_score.get("crs", 0.0)),
        json.dumps(sentiment_probs, ensure_ascii=False),
        json.dumps(emotion_probs, ensure_ascii=False),
        json.dumps(crisis_probs, ensure_ascii=False),
        analysis.get("model_version"),
    )


def _snapshot_values(record: Mapping[str, Any], analysis: Mapping[str, Any]):
    """Build one ``engagement_snapshots`` tuple from an analyzed post."""
    snapshot = analysis.get("engagement_snapshot")
    if not isinstance(snapshot, Mapping):
        return None
    return (
        record["post_id"],
        _parse_utc_timestamp(record["scraped_at"], "scraped_at"),
        int(snapshot.get("likes", 0) or 0),
        int(snapshot.get("comments", 0) or 0),
        int(snapshot.get("shares", 0) or 0),
        snapshot.get("followers"),
        snapshot.get("verified"),
        float(snapshot.get("velocity", 0.0) or 0.0),
        float(snapshot.get("acceleration", 0.0) or 0.0),
    )


def _poison_error_types() -> tuple[type[BaseException], ...]:
    """Errors caused by one bad *row*, as opposed to infrastructure problems.

    Only these may be quarantined. Connection loss, deadlocks, or a missing
    column/table (``ProgrammingError``) must propagate so Spark retries the batch
    instead of silently moving every post into ``failed_posts``.
    """
    import psycopg2

    return (
        psycopg2.DataError,
        psycopg2.IntegrityError,
        ValueError,  # includes json.JSONDecodeError and InvalidStreamMessage
        KeyError,
        TypeError,
    )


def _build_write_rows(items: list[Any]) -> Dict[str, list]:
    """Translate Spark rows into the tuples written to each table."""
    raw_posts: list = []
    entity_rows: list = []
    scored_rows: list = []
    snapshot_rows_by_key: Dict[Any, Any] = {}
    for row in items:
        record = row.asDict(recursive=True)
        raw_posts.append(
            (
                record["post_id"],
                record["platform"],
                record["url"],
                record["text"],
                record["clean_text"],
                record["author_id"],
                record["author_name"],
                record["lang"],
                _parse_utc_timestamp(record["created_at"], "created_at"),
                _parse_utc_timestamp(record["scraped_at"], "scraped_at"),
                record["is_truncated"],
            )
        )
        analysis = None
        if record.get("text_analysis_json"):
            try:
                analysis = json.loads(record["text_analysis_json"])
            except json.JSONDecodeError:
                logger.warning(
                    "Dropping invalid text_analysis_json for post %s",
                    record.get("post_id"),
                )
        if analysis is not None:
            snap_row = _snapshot_values(record, analysis)
            if snap_row is not None:
                snapshot_rows_by_key[(snap_row[0], snap_row[1])] = snap_row
        for link in json.loads(record["entity_links_json"]):
            entity_rows.append(
                (
                    record["post_id"],
                    link["brand_id"],
                    link["canonical_name"],
                    link["role"],
                    link["target_text"],
                    link["link_confidence"],
                    link["is_multi_brand"],
                    json.dumps(link["all_mentioned_brands"], ensure_ascii=False),
                    json.dumps(link["entity_details"], ensure_ascii=False),
                )
            )
            if analysis is not None:
                scored_rows.append(_scored_values(record, link, analysis))
    return {
        "raw_posts": raw_posts,
        "entities": entity_rows,
        "scored": scored_rows,
        "snapshots": list(snapshot_rows_by_key.values()),
    }


def _apply_write_rows(connection: Any, rows: Mapping[str, list]) -> None:
    """Execute the upserts for one prepared chunk (caller commits)."""
    from psycopg2.extras import execute_values

    from src.scoring.propagation import upsert_engagement_snapshots

    with connection.cursor() as cursor:
        execute_values(cursor, _UPSERT_RAW_POSTS, rows["raw_posts"], page_size=100)
        if rows["entities"]:
            execute_values(
                cursor,
                _UPSERT_POST_ENTITIES,
                rows["entities"],
                template="(%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)",
                page_size=100,
            )
        if rows["snapshots"]:
            upsert_engagement_snapshots(cursor, rows["snapshots"], page_size=100)
        if rows["scored"]:
            execute_values(
                cursor,
                _UPSERT_POSTS_SCORED,
                rows["scored"],
                template=_SCORED_TEMPLATE,
                page_size=100,
            )


_INSERT_FAILED_POST = """
INSERT INTO failed_posts (post_id, error, payload) VALUES (%s, %s, %s::jsonb);
"""


def _quarantine_post(connection: Any, item: Any, error: BaseException) -> None:
    """Park one unwritable post in ``failed_posts`` so the stream keeps moving."""
    post_id = ""
    try:
        record = item.asDict(recursive=True) if hasattr(item, "asDict") else dict(item)
        post_id = str(record.get("post_id") or "")
        payload = json.dumps(record, ensure_ascii=False, default=str)
        # JSONB rejects the \u0000 escape that json.dumps emits for NUL characters.
        payload = payload.replace("\\u0000", "")
        with connection.cursor() as cursor:
            cursor.execute(
                _INSERT_FAILED_POST,
                (post_id[:256], f"{type(error).__name__}: {error}"[:2000], payload),
            )
        connection.commit()
        logger.error(
            "Quarantined post %s in failed_posts: %s: %s",
            post_id,
            type(error).__name__,
            error,
        )
    except Exception:
        connection.rollback()
        logger.exception("Could not quarantine post %s; it is dropped", post_id)


_WRITE_COUNT_KEYS = ("raw_posts", "entities", "scored", "snapshots", "quarantined")


def _persist_items(
    connection: Any,
    items: list[Any],
    *,
    build: Callable[[list[Any]], Mapping[str, list]] = _build_write_rows,
    apply: Callable[[Any, Mapping[str, list]], None] = _apply_write_rows,
    quarantine: Callable[[Any, Any, BaseException], None] = _quarantine_post,
) -> Dict[str, int]:
    """Write ``items`` in one transaction; isolate poison rows on failure.

    A chunk that fails with a *data* error is retried row by row, and rows that
    still fail are quarantined. Any other error (connection lost, deadlock,
    schema mismatch) is re-raised so Spark retries the whole micro-batch.
    """
    totals = dict.fromkeys(_WRITE_COUNT_KEYS, 0)
    try:
        rows = build(items)
        apply(connection, rows)
        connection.commit()
    except Exception as exc:
        connection.rollback()
        if not isinstance(exc, _poison_error_types()):
            raise
        if len(items) > 1:
            logger.warning(
                "Bulk write of %d posts failed (%s: %s); retrying row by row",
                len(items),
                type(exc).__name__,
                exc,
            )
            for item in items:
                partial = _persist_items(
                    connection, [item], build=build, apply=apply, quarantine=quarantine
                )
                for key, value in partial.items():
                    totals[key] += value
            return totals
        quarantine(connection, items[0], exc)
        totals["quarantined"] = 1
        return totals
    totals["raw_posts"] = len(rows["raw_posts"])
    totals["entities"] = len(rows["entities"])
    totals["scored"] = len(rows["scored"])
    totals["snapshots"] = len(rows["snapshots"])
    return totals


def _write_partition(rows: Iterable[Any]) -> None:
    """Batch-upsert posts, entity links, snapshots and CRS scores from a Spark partition."""
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None:
        return

    import psycopg2

    connection = psycopg2.connect(_db_dsn())
    totals = dict.fromkeys(_WRITE_COUNT_KEYS, 0)

    def add(partial: Mapping[str, int]) -> None:
        for key, value in partial.items():
            totals[key] += value

    try:
        batch: list[Any] = []
        for row in chain((first,), iterator):
            batch.append(row)
            if len(batch) >= 100:
                add(_persist_items(connection, batch))
                batch = []
        if batch:
            add(_persist_items(connection, batch))
        logger.info(
            "Partition upsert complete: raw_posts=%d post_entities=%d snapshots=%d "
            "posts_scored=%d quarantined=%d",
            totals["raw_posts"],
            totals["entities"],
            totals["snapshots"],
            totals["scored"],
            totals["quarantined"],
        )
    finally:
        connection.close()


def _with_retries(
    func: Callable[[], Any],
    *,
    attempts: int = 3,
    delay_seconds: float = 2.0,
    label: str = "operation",
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Run ``func`` up to ``attempts`` times; re-raise the last error."""
    last_error: Optional[BaseException] = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return func()
        except Exception as exc:
            last_error = exc
            logger.warning("%s failed (attempt %d/%d): %s", label, attempt, attempts, exc)
            if attempt < attempts:
                sleep(delay_seconds * attempt)
    assert last_error is not None
    raise last_error


def _compute_bci_and_alerts(since_ts: datetime, batch_id: int) -> List[Dict[str, Any]]:
    """Aggregate brand windows and evaluate alerts; raises on any failure."""
    import psycopg2

    from src.alerts.dispatcher import process_brand_alerts
    from src.scoring.bci import aggregate_brand_windows

    conn = psycopg2.connect(_db_dsn())
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT brand_id, created_at
                FROM posts_scored
                WHERE scored_at >= %s;
                """,
                (since_ts,),
            )
            touched = [(row[0], row[1]) for row in cur.fetchall()]
            cur.execute(
                """
                SELECT COUNT(*), COUNT(*) FILTER (WHERE crs >= 70.0)
                FROM posts_scored
                WHERE scored_at >= %s;
                """,
                (since_ts,),
            )
            scored_cnt, high_risk_cnt = cur.fetchone()
        if not touched:
            logger.info("[batch=%s] No new brand-linked posts scored in this batch", batch_id)
            return []

        touched_brands = sorted({brand for brand, _ in touched})
        metrics = aggregate_brand_windows(conn, touched)
        dispatched = process_brand_alerts(conn, metrics)
        logger.info(
            "[batch=%s] Scored: posts=%d high_risk=%d brands=%s | brand_metrics_updated=%d alerts_dispatched=%d",
            batch_id,
            scored_cnt,
            high_risk_cnt,
            touched_brands,
            len(metrics),
            len(dispatched),
        )
        for event in dispatched:
            logger.info(
                "[batch=%s] Alert %s: brand=%s level=%s bci=%.1f summary=%s",
                batch_id,
                event.get("action"),
                event.get("brand_id"),
                event.get("level"),
                float(event.get("bci", 0.0)),
                event.get("summary"),
            )
        return dispatched
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _publish_alert_events(spark: Any, dispatched: List[Dict[str, Any]], batch_id: int) -> None:
    """Best-effort publish of alert events to Kafka.

    The alert row is already committed in Postgres, so a Kafka outage must not
    fail (and replay) the micro-batch; it is logged instead.
    """
    if not dispatched or not settings.kafka_alerts_topic:
        return
    try:
        rows = [
            (
                str(event["brand_id"]),
                json.dumps(event, ensure_ascii=False, default=str),
            )
            for event in dispatched
        ]
        alert_df = spark.createDataFrame(rows, ["key", "value"])
        (
            alert_df.write.format("kafka")
            .option("kafka.bootstrap.servers", settings.kafka_bootstrap_servers)
            .option("topic", settings.kafka_alerts_topic)
            .save()
        )
    except Exception:
        logger.exception(
            "[batch=%s] Could not publish %d alert events to Kafka topic %s",
            batch_id,
            len(dispatched),
            settings.kafka_alerts_topic,
        )


def _run_bci_and_alerts(spark: Any, since_ts: datetime, batch_id: int) -> None:
    """BCI aggregation + alert evaluation for posts scored in this batch.

    Failures are retried and then *raised*: swallowing them would let Spark
    commit the Kafka offsets and lose this batch's BCI/alerts forever. A raised
    error makes Spark replay the batch (all writes are idempotent upserts).
    """
    dispatched = _with_retries(
        lambda: _compute_bci_and_alerts(since_ts, batch_id),
        attempts=3,
        delay_seconds=2.0,
        label=f"[batch={batch_id}] BCI/alert step",
    )
    _publish_alert_events(spark, dispatched, batch_id)


_SCHEMA_UPGRADES: tuple[tuple[str, Optional[str]], ...] = (
    (
        "ALTER TABLE posts_scored ADD COLUMN IF NOT EXISTS aspects "
        "JSONB NOT NULL DEFAULT '[]'::jsonb",
        # Fallback for TimescaleDB builds that refuse NOT NULL on compressed hypertables.
        "ALTER TABLE posts_scored ADD COLUMN IF NOT EXISTS aspects JSONB DEFAULT '[]'::jsonb",
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS failed_posts (
            failed_id BIGSERIAL PRIMARY KEY,
            post_id TEXT,
            error TEXT NOT NULL,
            payload JSONB NOT NULL,
            failed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            reprocessed BOOLEAN NOT NULL DEFAULT FALSE
        )
        """,
        None,
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_failed_posts_failed_at ON failed_posts (failed_at DESC)",
        None,
    ),
)


def ensure_schema() -> bool:
    """Apply idempotent schema upgrades so old Docker volumes keep working.

    Fresh databases already contain these objects (``01_init_schema.sql``);
    existing volumes never re-run the init scripts, which would otherwise make
    every upsert fail on a missing column. Returns ``True`` when every upgrade
    was applied (or already present).
    """
    try:
        import psycopg2

        conn = psycopg2.connect(_db_dsn())
    except Exception as exc:
        logger.warning("Schema check skipped, Postgres unreachable: %s", exc)
        return False
    ok = True
    try:
        conn.autocommit = True
        for primary, fallback in _SCHEMA_UPGRADES:
            for statement in (primary, fallback):
                if statement is None:
                    continue
                try:
                    with conn.cursor() as cur:
                        cur.execute(statement)
                    break
                except Exception as exc:
                    logger.warning("Schema upgrade statement failed (%s): %s", exc, statement.strip()[:80])
            else:
                ok = False
                logger.error("Schema upgrade could not be applied: %s", primary.strip()[:80])
    finally:
        conn.close()
    return ok


def _sweep_stale_alerts_once() -> int:
    """Resolve open alerts whose brand has been quiet past the cooldown."""
    import psycopg2

    from src.alerts.dispatcher import resolve_stale_alerts

    conn = psycopg2.connect(_db_dsn())
    try:
        events = resolve_stale_alerts(conn)
    finally:
        conn.close()
    for event in events:
        logger.info(
            "Alert sweeper resolved alert %s for brand %s (%s)",
            event.get("alert_id"),
            event.get("brand_id"),
            event.get("summary"),
        )
    return len(events)


def _start_alert_sweeper() -> Optional[threading.Thread]:
    """Background thread that closes alerts of brands that went quiet.

    Alert resolution is otherwise evaluated only when a brand receives new
    posts, so an alert would stay open forever once the crisis traffic stops.
    """
    interval = settings.alert_sweep_interval_seconds
    if interval <= 0:
        return None

    def loop() -> None:
        while True:
            time.sleep(interval)
            try:
                _sweep_stale_alerts_once()
            except Exception:
                logger.exception("Alert sweeper iteration failed")

    thread = threading.Thread(target=loop, name="alert-sweeper", daemon=True)
    thread.start()
    return thread


def _build_streaming_frame(spark):
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        BooleanType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    source_schema = StructType(
        [
            StructField("adapter", StringType(), True),
            StructField("record_id", StringType(), True),
        ]
    )
    message_schema = StructType(
        [
            StructField("post_id", StringType(), True),
            StructField("platform", StringType(), True),
            StructField("url", StringType(), True),
            StructField("text", StringType(), True),
            StructField("author_id", StringType(), True),
            StructField("author_name", StringType(), True),
            StructField("followers", LongType(), True),
            StructField("verified", BooleanType(), True),
            StructField("likes", IntegerType(), True),
            StructField("comments", IntegerType(), True),
            StructField("shares", IntegerType(), True),
            StructField("lang", StringType(), True),
            StructField("created_at", StringType(), True),
            StructField("scraped_at", StringType(), True),
            StructField("is_truncated", BooleanType(), True),
            StructField("source", source_schema, True),
        ]
    )

    kafka_reader = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka_bootstrap_servers)
        .option("subscribe", settings.kafka_raw_topic)
        .option("startingOffsets", settings.spark_kafka_starting_offsets)
        .option("maxOffsetsPerTrigger", settings.spark_max_offsets_per_trigger)
        .option("failOnDataLoss", "true")
    )
    # Spark otherwise generates a random group id per query
    # (spark-kafka-source-<uuid>-<n>), which is hard to find in Kafka UI.
    if settings.kafka_consumer_group:
        kafka_reader = kafka_reader.option(
            "kafka.group.id", settings.kafka_consumer_group
        )
    kafka = kafka_reader.load()
    parsed = kafka.withColumn("_record", F.from_json(F.col("value").cast("string"), message_schema))
    invalid_reason = (
        F.when(F.col("_record").isNull(), F.lit("Invalid JSON object"))
        .when(
            F.col("_record.post_id").isNull() | (F.trim(F.col("_record.post_id")) == ""),
            F.lit("Missing or invalid post_id"),
        )
        .when(
            F.col("_record.platform").isNull() | (F.trim(F.col("_record.platform")) == ""),
            F.lit("Missing or invalid platform"),
        )
        .when(
            F.col("_record.text").isNull() | (F.trim(F.col("_record.text")) == ""),
            F.lit("Missing or invalid text"),
        )
        .when(F.to_timestamp(F.col("_record.created_at")).isNull(), F.lit("Invalid created_at"))
        .when(F.to_timestamp(F.col("_record.scraped_at")).isNull(), F.lit("Invalid scraped_at"))
    )
    # Over-long values would make Postgres reject the whole bulk insert (poison pill).
    for field, limit in FIELD_MAX_LENGTHS.items():
        invalid_reason = F.coalesce(
            invalid_reason,
            F.when(
                F.length(F.col(f"_record.{field}")) > limit,
                F.lit(f"{field} exceeds {limit} characters"),
            ),
        )
    return parsed.withColumn("_error", invalid_reason)


def _process_batch(batch_df: Any, batch_id: int) -> None:
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    t0 = time.monotonic()
    batch_df.persist()
    try:
        invalid = batch_df.filter(F.col("_error").isNotNull())
        invalid_count = invalid.count()
        if invalid_count:
            logger.warning(
                "[batch=%s] Sending %d invalid messages to %s",
                batch_id,
                invalid_count,
                settings.kafka_dead_letter_topic,
            )
            dead_letter = invalid.select(
                F.col("key").cast("string").alias("key"),
                F.to_json(
                    F.struct(
                        F.col("topic").alias("source_topic"),
                        F.col("partition").alias("source_partition"),
                        F.col("offset").alias("source_offset"),
                        F.col("_error").alias("error"),
                        F.current_timestamp().alias("failed_at"),
                        F.col("value").cast("string").alias("raw"),
                    )
                ).alias("value"),
            )
            dead_letter.write.format("kafka").option(
                "kafka.bootstrap.servers", settings.kafka_bootstrap_servers
            ).option("topic", settings.kafka_dead_letter_topic).save()

        valid = batch_df.filter(F.col("_error").isNull())
        valid_count = valid.count()
        if not valid_count:
            logger.info("[batch=%s] Empty valid set (invalid=%d)", batch_id, invalid_count)
            return

        latest = Window.partitionBy("_record.post_id").orderBy(
            F.to_timestamp(F.col("_record.scraped_at")).desc(),
            F.col("partition").desc(),
            F.col("offset").desc(),
        )
        distinct_posts = (
            valid.withColumn("_row_number", F.row_number().over(latest))
            .filter(F.col("_row_number") == 1)
            .select(F.col("value").cast("string").alias("value"))
        )
        distinct_count = distinct_posts.count()
        logger.info(
            "[batch=%s] Start: valid=%d invalid=%d distinct_posts=%d",
            batch_id,
            valid_count,
            invalid_count,
            distinct_count,
        )
        # Coalesce small/medium batches to 1 partition when dedup is enabled so
        # in-batch MinHash/LSH sees all posts together and avoids opening many
        # parallel DB connections for baseline queries.
        if settings.duplicate_detection_enabled and distinct_count <= 2000:
            distinct_posts = distinct_posts.coalesce(1)
        linked = distinct_posts.mapInPandas(_analyze_partition, schema=_output_schema())
        batch_started_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        linked.rdd.foreachPartition(_write_partition)
        _run_bci_and_alerts(batch_df.sparkSession, batch_started_at, batch_id)
        logger.info("[batch=%s] Completed in %.2fs", batch_id, time.monotonic() - t0)
    finally:
        batch_df.unpersist()


def run() -> None:
    from pyspark.sql import SparkSession

    if settings.spark_kafka_starting_offsets not in {"earliest", "latest"}:
        raise ValueError("SPARK_KAFKA_STARTING_OFFSETS must be 'earliest' or 'latest'")
    if settings.spark_trigger_interval_seconds < 1:
        raise ValueError("SPARK_TRIGGER_INTERVAL_SECONDS must be positive")
    if settings.spark_max_offsets_per_trigger < 1:
        raise ValueError("SPARK_MAX_OFFSETS_PER_TRIGGER must be positive")
    if settings.text_analysis_enabled:
        from src.processing.crisis_classifier import model_files_present

        if not model_files_present(settings.phase_b_model_dir):
            raise ValueError(
                "TEXT_ANALYSIS_ENABLED=true but Phase-B artifacts are missing from "
                f"{settings.phase_b_model_dir}. Set PHASE_B_MODEL_DIR or disable "
                "TEXT_ANALYSIS_ENABLED."
            )

    ensure_schema()
    spark = (
        SparkSession.builder.appName("realtime-reputation-entity-linking")
        .master(settings.spark_master)
        .config("spark.jars.packages", SPARK_KAFKA_PACKAGE)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(settings.spark_shuffle_partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(settings.log_level)
    stream = _build_streaming_frame(spark)
    query = (
        stream.writeStream.foreachBatch(_process_batch)
        .option("checkpointLocation", settings.spark_checkpoint_location)
        .trigger(processingTime=f"{settings.spark_trigger_interval_seconds} seconds")
        .start()
    )
    _start_alert_sweeper()
    logger.info(
        "Spark streaming started: topic=%s consumer_group=%s checkpoint=%s "
        "trigger=%ss max_offsets=%s ner=%s tier1=%s text_analysis=%s",
        settings.kafka_raw_topic,
        settings.kafka_consumer_group or "(random)",
        settings.spark_checkpoint_location,
        settings.spark_trigger_interval_seconds,
        settings.spark_max_offsets_per_trigger,
        settings.ner_enabled,
        settings.entity_linking_tier1_enabled,
        settings.text_analysis_enabled,
    )
    try:
        query.awaitTermination()
    finally:
        spark.stop()


def main() -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run()


if __name__ == "__main__":
    main()
