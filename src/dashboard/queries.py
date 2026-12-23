"""PostgreSQL / TimescaleDB data queries for the Streamlit monitoring dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.config import settings

TIME_RANGE_HOURS: Dict[str, Optional[int]] = {
    "1 giờ qua": 1,
    "6 giờ qua": 6,
    "24 giờ qua": 24,
    "7 ngày qua": 24 * 7,
    "30 ngày qua": 24 * 30,
    "1 năm qua": 24 * 365,
    "Toàn bộ": None,
}

BCI_LEVEL_META: Dict[int, Tuple[str, str]] = {
    0: ("Bình thường (Normal)", "#16a34a"),
    1: ("Theo dõi (Watch)", "#ca8a04"),
    2: ("Chú ý (Notice)", "#ea580c"),
    3: ("Nghiêm trọng (Critical)", "#dc2626"),
    4: ("Khẩn cấp (Emergency)", "#7e22ce"),
}

CRISIS_TYPE_LABELS: Dict[str, str] = {
    "product_safety": "An toàn sản phẩm",
    "fraud": "Gian lận / Lừa đảo",
    "data_breach": "Rò rỉ dữ liệu",
    "legal": "Pháp lý / Kiện tụng",
    "executive_scandal": "Bê bối lãnh đạo",
    "discrimination": "Phân biệt đối xử",
    "ethics_env": "Đạo đức & Môi trường",
    "operational": "Vận hành / Sự cố hệ thống",
    "product_quality": "Chất lượng sản phẩm",
    "customer_service": "Chăm sóc khách hàng",
    "pricing": "Giá cả / Phí dịch vụ",
    "financial_risk": "Rủi ro tài chính",
    "other": "Khác",
    "none": "Chưa phân loại",
}


def format_crisis_type(code: str) -> str:
    """Return a Vietnamese display label for a crisis taxonomy code."""
    normalized = str(code or "").strip().lower()
    if not normalized:
        return ""
    return CRISIS_TYPE_LABELS.get(normalized, code)


def compute_since(range_label: str, *, now: Optional[datetime] = None) -> Optional[datetime]:
    """Convert a UI time-range label to a UTC lower-bound timestamp (or None)."""
    hours = TIME_RANGE_HOURS.get(range_label)
    if hours is None:
        return None
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    else:
        ref = ref.astimezone(timezone.utc)
    return ref - timedelta(hours=hours)


def choose_time_bucket(range_label: str) -> str:
    """Select an appropriate PostgreSQL ``date_trunc`` bucket for the time range."""
    hours = TIME_RANGE_HOURS.get(range_label)
    if hours is not None and hours <= 6:
        return "minute"
    if hours is not None and hours <= 72:
        return "hour"
    return "day"


def db_dsn() -> str:
    if settings.database_url:
        return settings.database_url
    return (
        f"host={settings.postgres_host} port={settings.postgres_port} "
        f"dbname={settings.postgres_db} user={settings.postgres_user} "
        f"password={settings.postgres_password}"
    )


def open_connection():
    import psycopg2

    return psycopg2.connect(db_dsn())


def _build_filters(
    *,
    brand_id: Optional[str],
    since: Optional[datetime],
    time_col: str = "ps.created_at",
    brand_col: str = "ps.brand_id",
) -> Tuple[str, List[Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if brand_id and brand_id != "ALL":
        clauses.append(f"{brand_col} = %s")
        params.append(brand_id)
    if since is not None:
        clauses.append(f"{time_col} >= %s")
        params.append(since)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def fetch_active_brands(conn: Any) -> List[Dict[str, str]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT brand_id, canonical_name
            FROM brand_registry
            WHERE is_active = TRUE
            ORDER BY canonical_name ASC;
            """
        )
        return [{"brand_id": str(r[0]), "canonical_name": str(r[1])} for r in cur.fetchall()]


def fetch_kpis(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    since: Optional[datetime] = None,
    window_size: str = "5m",
) -> Dict[str, Any]:
    where_ps, params_ps = _build_filters(brand_id=brand_id, since=since)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                COUNT(*)::int AS total_scored,
                COUNT(*) FILTER (WHERE ps.crs >= 70.0)::int AS high_risk_count,
                COALESCE(AVG(ps.crs), 0.0)::float AS avg_crs,
                COALESCE(
                    AVG(CASE WHEN ps.sentiment_label = 'negative' OR ps.neg_prob >= 0.50 THEN 1.0 ELSE 0.0 END),
                    0.0
                )::float AS neg_share,
                COALESCE(
                    PERCENTILE_CONT(0.95) WITHIN GROUP (
                        ORDER BY EXTRACT(EPOCH FROM (ps.scored_at - rp.scraped_at))
                    ),
                    0.0
                )::float AS p95_lag_sec
            FROM posts_scored ps
            LEFT JOIN raw_posts rp ON rp.post_id = ps.post_id
            {where_ps};
            """,
            tuple(params_ps),
        )
        row = cur.fetchone() or (0, 0, 0.0, 0.0, 0.0)

        where_bm, params_bm = _build_filters(
            brand_id=brand_id,
            since=since,
            time_col="bm.window_start",
            brand_col="bm.brand_id",
        )
        bm_prefix = f"{where_bm} AND" if where_bm else "WHERE"
        cur.execute(
            f"""
            WITH latest AS (
                SELECT DISTINCT ON (bm.brand_id)
                    bm.brand_id, bm.bci, bm.level, bm.window_start
                FROM brand_metrics bm
                {bm_prefix} bm.window_size = %s
                ORDER BY bm.brand_id, bm.window_start DESC
            )
            SELECT COALESCE(MAX(bci), 0.0)::float, COALESCE(MAX(level), 0)::int
            FROM latest;
            """,
            tuple([*params_bm, window_size]),
        )
        bci_row = cur.fetchone() or (0.0, 0)

        where_al, params_al = _build_filters(
            brand_id=brand_id,
            since=None,
            time_col="created_at",
            brand_col="brand_id",
        )
        al_prefix = f"{where_al} AND" if where_al else "WHERE"
        cur.execute(
            f"SELECT COUNT(*)::int FROM alerts {al_prefix} status = 'open';",
            tuple(params_al),
        )
        open_alerts = int((cur.fetchone() or (0,))[0])

    return {
        "total_scored": int(row[0] or 0),
        "high_risk_count": int(row[1] or 0),
        "avg_crs": round(float(row[2] or 0.0), 2),
        "neg_share": round(float(row[3] or 0.0) * 100.0, 1),
        "p95_lag_sec": round(max(0.0, float(row[4] or 0.0)), 1),
        "current_bci": round(float(bci_row[0] or 0.0), 1),
        "current_level": int(bci_row[1] or 0),
        "open_alerts": open_alerts,
    }


def fetch_bci_timeseries(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    window_size: str = "5m",
    since: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    where_sql, params = _build_filters(
        brand_id=brand_id,
        since=since,
        time_col="window_start",
        brand_col="brand_id",
    )
    prefix = f"{where_sql} AND" if where_sql else "WHERE"
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT window_start, brand_id, bci, level, volume, neg_share, n_high, is_anomaly
            FROM brand_metrics
            {prefix} window_size = %s
            ORDER BY window_start ASC;
            """,
            tuple([*params, window_size]),
        )
        return [
            {
                "window_start": r[0],
                "brand_id": str(r[1]),
                "bci": float(r[2] or 0.0),
                "level": int(r[3] or 0),
                "volume": int(r[4] or 0),
                "neg_share": float(r[5] or 0.0) * 100.0,
                "n_high": int(r[6] or 0),
                "is_anomaly": bool(r[7]),
            }
            for r in cur.fetchall()
        ]


def fetch_volume_and_neg_timeseries(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    since: Optional[datetime] = None,
    bucket: str = "hour",
) -> List[Dict[str, Any]]:
    if bucket not in {"minute", "hour", "day"}:
        bucket = "hour"
    where_sql, params = _build_filters(brand_id=brand_id, since=since)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                date_trunc(%s, ps.created_at) AS ts_bucket,
                COUNT(*)::int AS volume,
                COALESCE(
                    AVG(CASE WHEN ps.sentiment_label = 'negative' OR ps.neg_prob >= 0.50 THEN 1.0 ELSE 0.0 END),
                    0.0
                )::float AS neg_share
            FROM posts_scored ps
            {where_sql}
            GROUP BY ts_bucket
            ORDER BY ts_bucket ASC;
            """,
            tuple([bucket, *params]),
        )
        return [
            {
                "ts_bucket": r[0],
                "volume": int(r[1] or 0),
                "neg_share": round(float(r[2] or 0.0) * 100.0, 1),
            }
            for r in cur.fetchall()
        ]


def fetch_brand_crs_summary(
    conn: Any, *, since: Optional[datetime] = None
) -> List[Dict[str, Any]]:
    where_sql, params = _build_filters(brand_id=None, since=since)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ps.brand_id,
                COUNT(*)::int AS posts,
                COALESCE(AVG(ps.crs), 0.0)::float AS avg_crs,
                COALESCE(MAX(ps.crs), 0.0)::float AS max_crs,
                COUNT(*) FILTER (WHERE ps.crs >= 70.0)::int AS high_risk
            FROM posts_scored ps
            {where_sql}
            GROUP BY ps.brand_id
            ORDER BY avg_crs DESC;
            """,
            tuple(params),
        )
        return [
            {
                "brand_id": str(r[0]),
                "posts": int(r[1] or 0),
                "avg_crs": round(float(r[2] or 0.0), 2),
                "max_crs": round(float(r[3] or 0.0), 2),
                "high_risk": int(r[4] or 0),
            }
            for r in cur.fetchall()
        ]


def fetch_crisis_distribution(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    since: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    where_sql, params = _build_filters(brand_id=brand_id, since=since)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                COALESCE(elem->>'type', elem->>'crisis_type') AS crisis_label,
                COUNT(*)::int AS cnt
            FROM posts_scored ps,
                 LATERAL jsonb_array_elements(ps.crisis_type) AS elem
            {where_sql}
            GROUP BY COALESCE(elem->>'type', elem->>'crisis_type')
            ORDER BY cnt DESC;
            """,
            tuple(params),
        )
        return [
            {
                "crisis_type": str(r[0]),
                "crisis_label": format_crisis_type(str(r[0])),
                "count": int(r[1] or 0),
            }
            for r in cur.fetchall()
            if r[0]
        ]


def fetch_sentiment_distribution(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    since: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    where_sql, params = _build_filters(brand_id=brand_id, since=since)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT COALESCE(ps.sentiment_label, 'neutral') AS sentiment, COUNT(*)::int AS cnt
            FROM posts_scored ps
            {where_sql}
            GROUP BY sentiment
            ORDER BY cnt DESC;
            """,
            tuple(params),
        )
        return [{"sentiment": str(r[0]), "count": int(r[1] or 0)} for r in cur.fetchall()]


def fetch_high_risk_posts(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    since: Optional[datetime] = None,
    min_crs: float = 70.0,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    where_sql, params = _build_filters(brand_id=brand_id, since=since)
    prefix = f"{where_sql} AND" if where_sql else "WHERE"
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ps.created_at,
                ps.brand_id,
                ps.platform,
                ps.crs,
                ps.sentiment_label,
                ps.neg_prob,
                ps.severity_topic,
                ps.url,
                COALESCE(rp.author_name, rp.author_id, '-') AS author,
                LEFT(COALESCE(rp.text, ''), 220) AS text_preview
            FROM posts_scored ps
            LEFT JOIN raw_posts rp ON rp.post_id = ps.post_id
            {prefix} ps.crs >= %s
            ORDER BY ps.crs DESC, ps.created_at DESC
            LIMIT %s;
            """,
            tuple([*params, float(min_crs), int(limit)]),
        )
        return [
            {
                "created_at": r[0],
                "brand_id": str(r[1]),
                "platform": str(r[2]),
                "crs": round(float(r[3] or 0.0), 1),
                "sentiment": str(r[4] or "neutral"),
                "neg_prob": round(float(r[5] or 0.0), 3),
                "severity_topic": round(float(r[6] or 0.0), 2),
                "url": str(r[7] or ""),
                "author": str(r[8] or "-"),
                "text_preview": str(r[9] or ""),
            }
            for r in cur.fetchall()
        ]


def fetch_scored_posts_with_entities(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    since: Optional[datetime] = None,
    platform: Optional[str] = None,
    sentiment: Optional[str] = None,
    crisis_type: Optional[str] = None,
    min_crs: float = 0.0,
    max_crs: float = 100.0,
    search_text: Optional[str] = None,
    sort_by: str = "crs",
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """Fetch per-post scores joined with linked brand & entity-linking details."""
    clauses: List[str] = []
    params: List[Any] = []

    if brand_id and brand_id != "ALL":
        clauses.append("ps.brand_id = %s")
        params.append(brand_id)
    if since is not None:
        clauses.append("ps.created_at >= %s")
        params.append(since)
    if platform and platform != "ALL":
        clauses.append("ps.platform = %s")
        params.append(platform)
    if sentiment and sentiment != "ALL":
        clauses.append("COALESCE(ps.sentiment_label, 'neutral') = %s")
        params.append(sentiment)
    if crisis_type and crisis_type != "ALL":
        clauses.append(
            "EXISTS (SELECT 1 FROM jsonb_array_elements(COALESCE(ps.crisis_type, '[]'::jsonb)) AS elem "
            "WHERE COALESCE(elem->>'type', elem->>'crisis_type') = %s)"
        )
        params.append(crisis_type)

    clauses.append("ps.crs >= %s AND ps.crs <= %s")
    params.extend([float(min_crs), float(max_crs)])

    if search_text and search_text.strip():
        like_pat = f"%{search_text.strip()}%"
        clauses.append("(COALESCE(rp.text, '') ILIKE %s OR ps.post_id ILIKE %s)")
        params.extend([like_pat, like_pat])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order_map = {
        "crs": "ps.crs DESC, ps.created_at DESC",
        "created_at": "ps.created_at DESC, ps.crs DESC",
        "neg_prob": "ps.neg_prob DESC, ps.crs DESC",
        "link_confidence": "COALESCE(pe.link_confidence, ps.link_confidence, 0.0) DESC, ps.crs DESC",
    }
    order_sql = order_map.get(sort_by, order_map["crs"])

    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ps.post_id,
                ps.created_at,
                ps.brand_id,
                COALESCE(pe.canonical_name, br.canonical_name, ps.brand_id) AS canonical_name,
                COALESCE(pe.role, ps.role, 'primary') AS role,
                COALESCE(pe.link_confidence, ps.link_confidence, 0.0)::float AS link_confidence,
                COALESCE(pe.is_multi_brand, FALSE) AS is_multi_brand,
                COALESCE(pe.all_mentioned_brands, '[]'::jsonb) AS all_mentioned_brands,
                COALESCE(pe.entity_details, '[]'::jsonb) AS entity_details,
                ps.platform,
                COALESCE(rp.author_name, rp.author_id, '-') AS author,
                ps.crs,
                COALESCE(ps.sentiment_label, 'neutral') AS sentiment_label,
                ps.neg_prob,
                ps.anger_prob,
                ps.disgust_prob,
                ps.severity_topic,
                COALESCE(ps.crisis_type, '[]'::jsonb) AS crisis_type,
                COALESCE(ps.url, rp.url, '') AS url,
                COALESCE(rp.text, '') AS full_text
            FROM posts_scored ps
            LEFT JOIN raw_posts rp ON rp.post_id = ps.post_id
            LEFT JOIN post_entities pe ON pe.post_id = ps.post_id AND pe.brand_id = ps.brand_id
            LEFT JOIN brand_registry br ON br.brand_id = ps.brand_id
            {where_sql}
            ORDER BY {order_sql}
            LIMIT %s;
            """,
            tuple([*params, int(limit)]),
        )
        rows: List[Dict[str, Any]] = []
        for r in cur.fetchall():
            all_brands = r[7] if isinstance(r[7], list) else []
            if not all_brands:
                all_brands = [str(r[2])]
            entity_details = r[8] if isinstance(r[8], list) else []
            matched_mentions = ", ".join(
                dict.fromkeys(
                    str(d.get("matched_mention", "")).strip()
                    for d in entity_details
                    if isinstance(d, dict) and str(d.get("matched_mention", "")).strip()
                )
            )
            crisis_items = r[17] if isinstance(r[17], list) else []
            crisis_labels = ", ".join(
                dict.fromkeys(
                    format_crisis_type(str(c.get("type") or c.get("crisis_type") or "").strip())
                    for c in crisis_items
                    if isinstance(c, dict) and str(c.get("type") or c.get("crisis_type") or "").strip()
                )
            )
            full_text = str(r[19] or "")
            rows.append(
                {
                    "post_id": str(r[0]),
                    "created_at": r[1],
                    "brand_id": str(r[2]),
                    "canonical_name": str(r[3]),
                    "role": str(r[4]),
                    "link_confidence": round(float(r[5] or 0.0), 3),
                    "is_multi_brand": bool(r[6]),
                    "linked_brands": ", ".join(str(b) for b in all_brands),
                    "matched_mentions": matched_mentions,
                    "platform": str(r[9]),
                    "author": str(r[10]),
                    "crs": round(float(r[11] or 0.0), 1),
                    "sentiment": str(r[12]),
                    "neg_prob": round(float(r[13] or 0.0), 3),
                    "anger_prob": round(float(r[14] or 0.0), 3),
                    "disgust_prob": round(float(r[15] or 0.0), 3),
                    "severity_topic": round(float(r[16] or 0.0), 2),
                    "crisis_types": crisis_labels,
                    "url": str(r[18] or ""),
                    "text_preview": full_text[:200],
                    "full_text": full_text,
                    "entity_details": entity_details,
                }
            )
        return rows


def fetch_alerts(
    conn: Any,
    *,
    brand_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if brand_id and brand_id != "ALL":
        clauses.append("brand_id = %s")
        params.append(brand_id)
    if status and status != "ALL":
        clauses.append("status = %s")
        params.append(status)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                alert_id::text,
                created_at,
                brand_id,
                level,
                bci,
                top_crisis_type,
                status,
                summary,
                acknowledged_by,
                feedback_correct
            FROM alerts
            {where_sql}
            ORDER BY created_at DESC
            LIMIT %s;
            """,
            tuple([*params, int(limit)]),
        )
        return [
            {
                "alert_id": str(r[0]),
                "created_at": r[1],
                "brand_id": str(r[2]),
                "level": int(r[3] or 0),
                "bci": round(float(r[4] or 0.0), 1),
                "top_crisis_type": str(r[5] or ""),
                "top_crisis_label": format_crisis_type(str(r[5] or "")),
                "status": str(r[6] or "open"),
                "summary": str(r[7] or ""),
                "acknowledged_by": r[8] or "",
                "feedback_correct": r[9],
            }
            for r in cur.fetchall()
        ]


def update_alert_feedback(
    conn: Any,
    *,
    alert_id: str,
    status: str,
    acknowledged_by: Optional[str] = None,
    feedback_correct: Optional[bool] = None,
    feedback_notes: Optional[str] = None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE alerts SET
                status = %s,
                acknowledged_at = CASE WHEN %s = 'acknowledged' THEN NOW() ELSE acknowledged_at END,
                acknowledged_by = COALESCE(%s, acknowledged_by),
                feedback_correct = COALESCE(%s, feedback_correct),
                feedback_notes = COALESCE(%s, feedback_notes)
            WHERE alert_id = %s::uuid;
            """,
            (
                status,
                status,
                acknowledged_by or None,
                feedback_correct,
                feedback_notes or None,
                alert_id,
            ),
        )
    conn.commit()
