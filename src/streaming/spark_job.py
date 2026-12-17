"""Kafka-to-Postgres Structured Streaming job for entity linking."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from itertools import chain
from typing import Any, Dict, Iterable, Iterator, Mapping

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


def decode_raw_mention(raw_value: str | bytes) -> Dict[str, Any]:
    """Parse and validate a canonical raw_mentions Kafka message."""
    try:
        payload = json.loads(raw_value)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidStreamMessage("Kafka value is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise InvalidStreamMessage("Kafka value must be a JSON object")

    for field in ("post_id", "platform", "text"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise InvalidStreamMessage(f"Missing or invalid {field}")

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
        "_unknown_mentions": list(getattr(result, "unknown_mentions", None) or []),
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
    """Load recent ``(post_id, text)`` pairs for cross-batch MinHash lookback."""
    if hours <= 0:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(hours=int(hours))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT post_id, COALESCE(NULLIF(clean_text, ''), text) AS body
            FROM raw_posts
            WHERE scraped_at >= %s
            ORDER BY scraped_at ASC
            LIMIT %s;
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

    try:
        import psycopg2

        conn = psycopg2.connect(_db_dsn())
        try:
            prior_snapshots = fetch_latest_snapshots(
                conn, [str(p.get("post_id") or "") for p in payloads]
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
    if hasattr(linker, "refresh_if_stale"):
        linker.refresh_if_stale()

    for frame in pdf_iterator:
        payloads = [
            decode_raw_mention(value) for value in frame["value"].tolist()
        ]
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
            row = link_raw_mention(payload, linker)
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
    topics, crisis_type, severity_topic, spam_prob, is_duplicate, cluster_id,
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
    "%s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s)"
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
    """Build one ``posts_scored`` tuple for a (post, brand) pair."""
    brand_id = link["brand_id"]
    brand_score = (analysis.get("brands") or {}).get(brand_id) or {}
    emotion_probs = analysis.get("emotion_probs") or {}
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
        float(analysis.get("neg_prob", 0.0)),
        float(emotion_probs.get("anger", 0.0)),
        float(emotion_probs.get("disgust", 0.0)),
        analysis.get("sentiment_label", "neutral"),
        json.dumps(analysis.get("topics") or [], ensure_ascii=False),
        json.dumps(analysis.get("crisis_type") or [], ensure_ascii=False),
        float(analysis.get("severity_topic", 0.0)),
        float(analysis.get("spam_prob", 0.0)),
        bool(analysis.get("is_duplicate", False)),
        analysis.get("cluster_id"),
        float(brand_score.get("crs", 0.0)),
        json.dumps(analysis.get("sentiment_probs") or {}, ensure_ascii=False),
        json.dumps(emotion_probs, ensure_ascii=False),
        json.dumps(analysis.get("crisis_probs") or {}, ensure_ascii=False),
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


def _write_partition(rows: Iterable[Any]) -> None:
    """Batch-upsert posts, entity links, snapshots and CRS scores from a Spark partition."""
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None:
        return

    import psycopg2
    from psycopg2.extras import execute_values

    from src.scoring.propagation import upsert_engagement_snapshots

    connection = psycopg2.connect(_db_dsn())
    total_raw = 0
    total_entities = 0
    total_scored = 0
    total_snapshots = 0
    try:
        batch = []

        def flush(items: list[Any]) -> None:
            nonlocal total_raw, total_entities, total_scored, total_snapshots
            raw_posts = []
            entity_rows = []
            scored_rows = []
            snapshot_rows_by_key = {}
            unknown_candidates = []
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
                    if settings.brand_discovery_enabled:
                        for unk in analysis.get("unknown_mentions") or ():
                            unknown_candidates.append(unk)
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

            snapshot_rows = list(snapshot_rows_by_key.values())
            with connection.cursor() as cursor:
                execute_values(cursor, _UPSERT_RAW_POSTS, raw_posts, page_size=100)
                if entity_rows:
                    execute_values(
                        cursor,
                        _UPSERT_POST_ENTITIES,
                        entity_rows,
                        template="(%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)",
                        page_size=100,
                    )
                if snapshot_rows:
                    upsert_engagement_snapshots(cursor, snapshot_rows, page_size=100)
                if scored_rows:
                    execute_values(
                        cursor,
                        _UPSERT_POSTS_SCORED,
                        scored_rows,
                        template=_SCORED_TEMPLATE,
                        page_size=100,
                    )
            connection.commit()
            if unknown_candidates:
                try:
                    from src.storage.repositories import BrandCandidateRepository

                    BrandCandidateRepository.upsert_discovered_batch(unknown_candidates, commit=True)
                except Exception as exc:
                    logger.warning("Could not persist discovered brand candidates (%s)", exc)
            total_raw += len(raw_posts)
            total_entities += len(entity_rows)
            total_scored += len(scored_rows)
            total_snapshots += len(snapshot_rows)

        for row in chain((first,), iterator):
            batch.append(row)
            if len(batch) >= 100:
                flush(batch)
                batch.clear()
        if batch:
            flush(batch)
        logger.info(
            "Partition upsert complete: raw_posts=%d post_entities=%d snapshots=%d posts_scored=%d",
            total_raw,
            total_entities,
            total_snapshots,
            total_scored,
        )
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _run_bci_and_alerts(spark: Any, since_ts: datetime, batch_id: int) -> None:
    """Aggregate brand windows and evaluate alerts for posts scored in this batch."""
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
            return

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
        if dispatched and settings.kafka_alerts_topic:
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
        conn.rollback()
        logger.exception("Failed BCI/alert step in micro-batch %s", batch_id)
    finally:
        conn.close()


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

    spark = (
        SparkSession.builder.appName("realtime-reputation-entity-linking")
        .master(settings.spark_master)
        .config("spark.jars.packages", SPARK_KAFKA_PACKAGE)
        .config("spark.sql.session.timeZone", "UTC")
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
