"""Data Access Objects (Repositories) for all database tables."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.storage.db import get_db_cursor, batch_insert, fast_execute_values


class BrandRegistryRepository:
    """Repository for brand_registry table."""

    @staticmethod
    def get_brand(brand_id: str) -> Optional[Dict[str, Any]]:
        with get_db_cursor(commit=False) as cur:
            cur.execute("SELECT * FROM brand_registry WHERE brand_id = %s", (brand_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    @staticmethod
    def list_active_brands() -> List[Dict[str, Any]]:
        with get_db_cursor(commit=False) as cur:
            cur.execute("SELECT * FROM brand_registry WHERE is_active = TRUE ORDER BY canonical_name ASC")
            return [dict(row) for row in cur.fetchall()]

    @staticmethod
    def get_catalog_version() -> Tuple[int, Optional[datetime]]:
        """Lightweight catalog version check for TTL hot-reload in Spark workers."""
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                "SELECT COUNT(*)::int AS cnt, MAX(updated_at) AS max_updated "
                "FROM brand_registry WHERE is_active = TRUE;"
            )
            row = cur.fetchone()
            if not row:
                return 0, None
            return int(row["cnt"] or 0), row["max_updated"]

    @staticmethod
    def upsert_brand(brand_dict: Dict[str, Any], commit: bool = True):
        query = """
        INSERT INTO brand_registry (
            brand_id, canonical_name, aliases, products,
            domains, ambiguous_aliases,
            target_languages, description, is_active, updated_at
        ) VALUES (
            %(brand_id)s, %(canonical_name)s, %(aliases)s, %(products)s,
            %(domains)s, %(ambiguous_aliases)s,
            %(target_languages)s, %(description)s, %(is_active)s, NOW()
        )
        ON CONFLICT (brand_id) DO UPDATE SET
            canonical_name = EXCLUDED.canonical_name,
            aliases = EXCLUDED.aliases,
            products = EXCLUDED.products,
            domains = EXCLUDED.domains,
            ambiguous_aliases = EXCLUDED.ambiguous_aliases,
            target_languages = EXCLUDED.target_languages,
            description = EXCLUDED.description,
            is_active = EXCLUDED.is_active,
            updated_at = NOW();
        """
        payload = {
            "brand_id": brand_dict["brand_id"],
            "canonical_name": brand_dict["canonical_name"],
            "aliases": json.dumps(brand_dict.get("aliases", [])),
            "products": json.dumps(brand_dict.get("products", [])),
            "domains": json.dumps(brand_dict.get("domains", [])),
            "ambiguous_aliases": json.dumps(brand_dict.get("ambiguous_aliases", [])),
            "target_languages": json.dumps(brand_dict.get("target_languages", ["vi", "en"])),
            "description": brand_dict.get("description", ""),
            "is_active": brand_dict.get("is_active", True),
        }
        with get_db_cursor(commit=commit) as cur:
            cur.execute(query, payload)


class BrandCandidateRepository:
    """Repository for ``brand_candidates`` discovered by Tier-4 NER and enriched by LLM."""

    @staticmethod
    def upsert_discovered_batch(
        candidates: List[Dict[str, Any]], commit: bool = True
    ) -> int:
        """Aggregate and upsert newly discovered UNKNOWN_ORG mentions."""
        if not candidates:
            return 0
        merged: Dict[str, Dict[str, Any]] = {}
        for item in candidates:
            norm = str(item.get("normalized_name") or "").strip().lower()
            display = str(item.get("display_name") or norm).strip()
            if not norm or not display:
                continue
            entry = merged.setdefault(
                norm,
                {
                    "normalized_name": norm,
                    "display_name": display,
                    "mention_count": 0,
                    "post_ids": [],
                    "contexts": [],
                },
            )
            entry["mention_count"] += int(item.get("mention_count", 1) or 1)
            pid = str(item.get("post_id") or "").strip()
            if pid and pid not in entry["post_ids"] and len(entry["post_ids"]) < 10:
                entry["post_ids"].append(pid)
            ctx = str(item.get("context") or "").strip()
            if ctx and ctx not in entry["contexts"] and len(entry["contexts"]) < 5:
                entry["contexts"].append(ctx[:300])

        if not merged:
            return 0

        query = """
        INSERT INTO brand_candidates (
            normalized_name, display_name, mention_count, distinct_posts,
            sample_post_ids, sample_contexts, status, first_seen_at, last_seen_at, updated_at
        ) VALUES %s
        ON CONFLICT (normalized_name) DO UPDATE SET
            mention_count = brand_candidates.mention_count + EXCLUDED.mention_count,
            distinct_posts = brand_candidates.distinct_posts + EXCLUDED.distinct_posts,
            sample_post_ids = (
                SELECT COALESCE(jsonb_agg(val), '[]'::jsonb)
                FROM (
                    SELECT DISTINCT val
                    FROM jsonb_array_elements_text(
                        brand_candidates.sample_post_ids || EXCLUDED.sample_post_ids
                    ) AS t(val)
                    LIMIT 10
                ) s
            ),
            sample_contexts = (
                SELECT COALESCE(jsonb_agg(val), '[]'::jsonb)
                FROM (
                    SELECT DISTINCT val
                    FROM jsonb_array_elements_text(
                        brand_candidates.sample_contexts || EXCLUDED.sample_contexts
                    ) AS t(val)
                    LIMIT 5
                ) s
            ),
            last_seen_at = NOW(),
            updated_at = NOW();
        """
        values = [
            (
                v["normalized_name"],
                v["display_name"],
                v["mention_count"],
                max(1, len(v["post_ids"])),
                json.dumps(v["post_ids"], ensure_ascii=False),
                json.dumps(v["contexts"], ensure_ascii=False),
                "discovered",
            )
            for v in merged.values()
        ]
        fast_execute_values(
            query,
            values,
            template="(%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, NOW(), NOW(), NOW())",
            commit=commit,
        )
        return len(values)

    @staticmethod
    def list_pending_enrichment(
        *, min_mentions: int = 3, min_posts: int = 2, limit: int = 20
    ) -> List[Dict[str, Any]]:
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT *
                FROM brand_candidates
                WHERE status = 'discovered'
                  AND mention_count >= %s
                  AND distinct_posts >= %s
                ORDER BY mention_count DESC, last_seen_at DESC
                LIMIT %s;
                """,
                (int(min_mentions), int(min_posts), int(limit)),
            )
            return [dict(row) for row in cur.fetchall()]

    @staticmethod
    def list_candidates(
        *, status: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM brand_candidates"
        params: List[Any] = []
        if status and status != "ALL":
            query += " WHERE status = %s"
            params.append(status)
        query += " ORDER BY mention_count DESC, last_seen_at DESC LIMIT %s;"
        params.append(int(limit))
        with get_db_cursor(commit=False) as cur:
            cur.execute(query, tuple(params))
            return [dict(row) for row in cur.fetchall()]

    @staticmethod
    def get_candidate(normalized_name: str) -> Optional[Dict[str, Any]]:
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                "SELECT * FROM brand_candidates WHERE normalized_name = %s;",
                (normalized_name.strip().lower(),),
            )
            row = cur.fetchone()
            return dict(row) if row else None

    @staticmethod
    def save_enrichment_result(
        *,
        normalized_name: str,
        status: str,
        llm_model: Optional[str] = None,
        confidence: float = 0.0,
        enriched_payload: Optional[Dict[str, Any]] = None,
        registered_brand_id: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        commit: bool = True,
    ) -> None:
        with get_db_cursor(commit=commit) as cur:
            cur.execute(
                """
                UPDATE brand_candidates SET
                    status = %s,
                    llm_model = COALESCE(%s, llm_model),
                    enrichment_confidence = %s,
                    enriched_payload = COALESCE(%s::jsonb, enriched_payload),
                    registered_brand_id = COALESCE(%s, registered_brand_id),
                    rejection_reason = %s,
                    enriched_at = NOW(),
                    updated_at = NOW()
                WHERE normalized_name = %s;
                """,
                (
                    status,
                    llm_model,
                    float(confidence),
                    json.dumps(enriched_payload, ensure_ascii=False)
                    if enriched_payload is not None
                    else None,
                    registered_brand_id,
                    rejection_reason,
                    normalized_name.strip().lower(),
                ),
            )


class RawPostsRepository:
    """Repository for raw_posts table (stores 1 raw document per post_id)."""

    @staticmethod
    def upsert_post(post_dict: Dict[str, Any], commit: bool = True):
        query = """
        INSERT INTO raw_posts (
            post_id, platform, url, text, clean_text,
            author_id, author_name, lang,
            created_at, scraped_at, is_truncated
        ) VALUES (
            %(post_id)s, %(platform)s, %(url)s, %(text)s, %(clean_text)s,
            %(author_id)s, %(author_name)s, %(lang)s,
            %(created_at)s, %(scraped_at)s, %(is_truncated)s
        )
        ON CONFLICT (post_id) DO UPDATE SET
            text = EXCLUDED.text,
            clean_text = EXCLUDED.clean_text,
            author_id = EXCLUDED.author_id,
            author_name = EXCLUDED.author_name,
            scraped_at = EXCLUDED.scraped_at,
            is_truncated = EXCLUDED.is_truncated;
        """
        with get_db_cursor(commit=commit) as cur:
            cur.execute(query, post_dict)

    @staticmethod
    def get_post(post_id: str) -> Optional[Dict[str, Any]]:
        with get_db_cursor(commit=False) as cur:
            cur.execute("SELECT * FROM raw_posts WHERE post_id = %s", (post_id,))
            row = cur.fetchone()
            return dict(row) if row else None


class PostsScoredRepository:
    """Repository for posts_scored table (Target-dependent scoring: 1 row per brand_id)."""

    @staticmethod
    def upsert_batch(records: List[Dict[str, Any]], commit: bool = True):
        """Bulk upsert scored posts, highly optimized for PySpark foreachBatch."""
        if not records:
            return

        query = """
        INSERT INTO posts_scored (
            post_id, brand_id, created_at, scored_at, lang,
            platform, url, role, link_confidence, neg_prob,
            anger_prob, disgust_prob, sentiment_label, topics,
            crisis_type, severity_topic, spam_prob, is_duplicate,
            cluster_id, crs, sentiment_probs, emotion_probs,
            crisis_probs, model_version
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

        values = []
        for r in records:
            values.append((
                r["post_id"],
                r["brand_id"],
                r["created_at"],
                r.get("scored_at", datetime.utcnow()),
                r.get("lang", "vi"),
                r["platform"],
                r["url"],
                r.get("role", "primary"),
                float(r.get("link_confidence", 1.0)),
                float(r.get("neg_prob", 0.0)),
                float(r.get("anger_prob", 0.0)),
                float(r.get("disgust_prob", 0.0)),
                r.get("sentiment_label", "neutral"),
                json.dumps(r.get("topics", [])),
                json.dumps(r.get("crisis_type", [])),
                float(r.get("severity_topic", 0.0)),
                float(r.get("spam_prob", 0.0)),
                bool(r.get("is_duplicate", False)),
                r.get("cluster_id"),
                float(r.get("crs", 0.0)),
                json.dumps(r.get("sentiment_probs", {})),
                json.dumps(r.get("emotion_probs", {})),
                json.dumps(r.get("crisis_probs", {})),
                r.get("model_version"),
            ))

        fast_execute_values(query, values, commit=commit)

    @staticmethod
    def get_high_risk_posts(
        brand_id: str, limit: int = 20, min_crs: float = 70.0
    ) -> List[Dict[str, Any]]:
        """Retrieve highest risk posts for the Streamlit dashboard."""
        query = """
        SELECT post_id, brand_id, created_at, role, neg_prob, crs, url, platform, lang, crisis_type
        FROM posts_scored
        WHERE brand_id = %s AND crs >= %s
        ORDER BY crs DESC, created_at DESC
        LIMIT %s;
        """
        with get_db_cursor(commit=False) as cur:
            cur.execute(query, (brand_id, min_crs, limit))
            return [dict(row) for row in cur.fetchall()]


class EngagementRepository:
    """Repository for engagement_snapshots table."""

    @staticmethod
    def record_snapshot(snapshot: Dict[str, Any], commit: bool = True):
        query = """
        INSERT INTO engagement_snapshots (
            post_id, scraped_at, likes, comments, shares,
            followers, verified, velocity, acceleration
        ) VALUES (
            %(post_id)s, %(scraped_at)s, %(likes)s, %(comments)s, %(shares)s,
            %(followers)s, %(verified)s, %(velocity)s, %(acceleration)s
        )
        ON CONFLICT (post_id, scraped_at) DO UPDATE SET
            likes = EXCLUDED.likes,
            comments = EXCLUDED.comments,
            shares = EXCLUDED.shares,
            velocity = EXCLUDED.velocity,
            acceleration = EXCLUDED.acceleration;
        """
        with get_db_cursor(commit=commit) as cur:
            cur.execute(query, snapshot)

    @staticmethod
    def get_snapshots(post_id: str) -> List[Dict[str, Any]]:
        query = """
        SELECT * FROM engagement_snapshots
        WHERE post_id = %s
        ORDER BY scraped_at ASC;
        """
        with get_db_cursor(commit=False) as cur:
            cur.execute(query, (post_id,))
            return [dict(row) for row in cur.fetchall()]


class BrandMetricsRepository:
    """Repository for brand_metrics table (BCI & Aggregated windows)."""

    @staticmethod
    def upsert_metric(metric: Dict[str, Any], commit: bool = True):
        query = """
        INSERT INTO brand_metrics (
            brand_id, window_start, window_size, window_end,
            volume, neg_share, n_high, max_crs, p90_crs,
            unique_authors, platform_count, bci, level,
            anomaly_score, is_anomaly, created_at
        ) VALUES (
            %(brand_id)s, %(window_start)s, %(window_size)s, %(window_end)s,
            %(volume)s, %(neg_share)s, %(n_high)s, %(max_crs)s, %(p90_crs)s,
            %(unique_authors)s, %(platform_count)s, %(bci)s, %(level)s,
            %(anomaly_score)s, %(is_anomaly)s, NOW()
        )
        ON CONFLICT (brand_id, window_start, window_size) DO UPDATE SET
            window_end = EXCLUDED.window_end,
            volume = EXCLUDED.volume,
            neg_share = EXCLUDED.neg_share,
            n_high = EXCLUDED.n_high,
            max_crs = EXCLUDED.max_crs,
            p90_crs = EXCLUDED.p90_crs,
            unique_authors = EXCLUDED.unique_authors,
            platform_count = EXCLUDED.platform_count,
            bci = EXCLUDED.bci,
            level = EXCLUDED.level,
            anomaly_score = EXCLUDED.anomaly_score,
            is_anomaly = EXCLUDED.is_anomaly;
        """
        with get_db_cursor(commit=commit) as cur:
            cur.execute(query, metric)

    @staticmethod
    def get_latest_bci(brand_id: str, window_size: str = "60m") -> Optional[Dict[str, Any]]:
        query = """
        SELECT * FROM brand_metrics
        WHERE brand_id = %s AND window_size = %s
        ORDER BY window_start DESC
        LIMIT 1;
        """
        with get_db_cursor(commit=False) as cur:
            cur.execute(query, (brand_id, window_size))
            row = cur.fetchone()
            return dict(row) if row else None


class AlertsRepository:
    """Repository for alerts table."""

    @staticmethod
    def create_alert(alert_dict: Dict[str, Any], commit: bool = True) -> str:
        query = """
        INSERT INTO alerts (
            brand_id, level, bci, top_crisis_type,
            top_post_ids, summary, status, created_at
        ) VALUES (
            %(brand_id)s, %(level)s, %(bci)s, %(top_crisis_type)s,
            %(top_post_ids)s, %(summary)s, %(status)s, NOW()
        ) RETURNING alert_id;
        """
        payload = dict(alert_dict)
        if "top_post_ids" in payload and not isinstance(payload["top_post_ids"], str):
            payload["top_post_ids"] = json.dumps(payload["top_post_ids"])
        if "status" not in payload:
            payload["status"] = "open"

        with get_db_cursor(commit=commit) as cur:
            cur.execute(query, payload)
            row = cur.fetchone()
            return str(row["alert_id"])

    @staticmethod
    def list_open_alerts(brand_id: Optional[str] = None) -> List[Dict[str, Any]]:
        query = "SELECT * FROM alerts WHERE status = 'open'"
        params = []
        if brand_id:
            query += " AND brand_id = %s"
            params.append(brand_id)
        query += " ORDER BY level DESC, created_at DESC;"

        with get_db_cursor(commit=False) as cur:
            cur.execute(query, tuple(params))
            return [dict(row) for row in cur.fetchall()]

    @staticmethod
    def update_status(
        alert_id: str,
        status: str,
        acknowledged_by: Optional[str] = None,
        feedback_correct: Optional[bool] = None,
        feedback_notes: Optional[str] = None,
        commit: bool = True,
    ):
        query = """
        UPDATE alerts SET
            status = %(status)s,
            acknowledged_at = CASE WHEN %(status)s = 'acknowledged' THEN NOW() ELSE acknowledged_at END,
            acknowledged_by = COALESCE(%(acknowledged_by)s, acknowledged_by),
            feedback_correct = COALESCE(%(feedback_correct)s, feedback_correct),
            feedback_notes = COALESCE(%(feedback_notes)s, feedback_notes)
        WHERE alert_id = %(alert_id)s;
        """
        payload = {
            "alert_id": alert_id,
            "status": status,
            "acknowledged_by": acknowledged_by,
            "feedback_correct": feedback_correct,
            "feedback_notes": feedback_notes,
        }
        with get_db_cursor(commit=commit) as cur:
            cur.execute(query, payload)
