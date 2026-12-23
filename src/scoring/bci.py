"""Brand Crisis Index (BCI) mathematics and sliding-window aggregation.

Implements the brand-level scoring model documented in
``docs/data_architecture.md`` (section 5.2):

    A_vol  = clip(volume_zscore / 5, 0, 1)
    A_neg  = clip((neg_share - mu_neg) / (3 * sigma_neg), 0, 1)
    A_crit = clip(n_high / 5 + 0.2 * I(max_crs >= 85), 0, 1)
    A_diff = 0.5 * min(1, platform_count / 4) + 0.5 * min(1, unique_authors / 20)
    BCI    = 100 * (0.30 * A_vol + 0.25 * A_neg + 0.30 * A_crit + 0.15 * A_diff)

Levels (section 6):
    0: 0..24   (Normal)
    1: 25..49  (Watch)
    2: 50..69  (Notice)
    3: 70..84  (Critical)
    4: 85..100 (Emergency)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

WINDOW_SECONDS: Dict[str, int] = {
    "5m": 5 * 60,
    "15m": 15 * 60,
    "60m": 60 * 60,
    "24h": 24 * 60 * 60,
}
DEFAULT_WINDOW_SIZES: Tuple[str, ...] = ("5m", "15m", "60m", "24h")

HIGH_RISK_CRS_THRESHOLD = 70.0
EMERGENCY_CRS_THRESHOLD = 85.0
NEGATIVE_PROB_THRESHOLD = 0.50
# Bayesian / Laplace pseudo-count pulling low-volume neg_share toward baseline mean_neg
# so a single isolated negative post (1/1 = 100%) does not falsely trigger Watch level.
NEG_SHARE_PRIOR_WEIGHT = 3.0


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if value is None or math.isnan(value):
        return lo
    return max(lo, min(hi, float(value)))


def bci_level(bci: float) -> int:
    """Map BCI [0..100] to the documented 0..4 severity scale."""
    if bci >= 85.0:
        return 4
    if bci >= 70.0:
        return 3
    if bci >= 50.0:
        return 2
    if bci >= 25.0:
        return 1
    return 0


def align_window_start(ts: datetime, window_size: str) -> datetime:
    """Floor a UTC timestamp to the start of its tumbling window."""
    if window_size not in WINDOW_SECONDS:
        raise ValueError(f"Unsupported window_size: {window_size!r}")
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    step = WINDOW_SECONDS[window_size]
    epoch = int(ts.timestamp())
    floored = epoch - (epoch % step)
    return datetime.fromtimestamp(floored, tz=timezone.utc)


@dataclass(frozen=True)
class BaselineStats:
    """14-day baseline statistics for volume and negative share."""

    mean_vol: float = 2.0
    std_vol: float = 2.0
    mean_neg: float = 0.15
    std_neg: float = 0.15


@dataclass(frozen=True)
class BCIResult:
    """Computed BCI plus normalized sub-components for auditability."""

    bci: float
    level: int
    a_vol: float
    a_neg: float
    a_crit: float
    a_diff: float
    volume_zscore: float
    anomaly_score: float
    is_anomaly: bool


def compute_bci(
    *,
    volume: int,
    neg_share: float,
    n_high: int,
    max_crs: float,
    unique_authors: int,
    platform_count: int,
    baseline: Optional[BaselineStats] = None,
    unique_clusters: Optional[int] = None,
    high_risk_clusters: Optional[int] = None,
    active_platforms: Optional[int] = None,
    has_author_ids: bool = True,
) -> BCIResult:
    """Compute Brand Crisis Index (BCI) for one brand window.

    Adapts volume, critical-count, and diversity components when clustering
    or platform/author metadata is partially unavailable.
    """
    if volume <= 0:
        return BCIResult(
            bci=0.0,
            level=0,
            a_vol=0.0,
            a_neg=0.0,
            a_crit=0.0,
            a_diff=0.0,
            volume_zscore=0.0,
            anomaly_score=0.0,
            is_anomaly=False,
        )

    base = baseline or BaselineStats()
    std_vol = max(float(base.std_vol), 1.0)
    std_neg = max(float(base.std_neg), 0.05)

    effective_volume = (
        0.7 * float(unique_clusters) + 0.3 * float(volume)
        if unique_clusters is not None and unique_clusters > 0
        else float(volume)
    )
    effective_n_high = (
        float(high_risk_clusters)
        if high_risk_clusters is not None
        else float(n_high)
    )

    volume_zscore = (effective_volume - float(base.mean_vol)) / std_vol
    smoothed_neg_share = (
        float(volume) * float(neg_share) + NEG_SHARE_PRIOR_WEIGHT * float(base.mean_neg)
    ) / (float(volume) + NEG_SHARE_PRIOR_WEIGHT)
    neg_zscore = (smoothed_neg_share - float(base.mean_neg)) / std_neg

    a_vol = _clip(volume_zscore / 5.0)
    a_neg = _clip(neg_zscore / 3.0)
    a_crit = _clip(
        effective_n_high / 5.0 + (0.2 if float(max_crs) >= EMERGENCY_CRS_THRESHOLD else 0.0)
    )

    platform_denom = float(max(1, min(4, active_platforms))) if active_platforms is not None else 4.0
    platform_ratio = min(1.0, float(platform_count) / platform_denom)
    if has_author_ids:
        a_diff = 0.5 * platform_ratio + 0.5 * min(1.0, float(unique_authors) / 20.0)
    else:
        a_diff = platform_ratio

    bci = max(
        0.0,
        min(
            100.0,
            100.0 * (0.30 * a_vol + 0.25 * a_neg + 0.30 * a_crit + 0.15 * a_diff),
        ),
    )
    level = bci_level(bci)
    anomaly_score = max(0.0, volume_zscore, neg_zscore)
    is_anomaly = volume_zscore >= 2.5 or level >= 2

    return BCIResult(
        bci=round(bci, 4),
        level=level,
        a_vol=round(a_vol, 6),
        a_neg=round(a_neg, 6),
        a_crit=round(a_crit, 6),
        a_diff=round(a_diff, 6),
        volume_zscore=round(volume_zscore, 4),
        anomaly_score=round(anomaly_score, 4),
        is_anomaly=is_anomaly,
    )


def _fetch_baseline(
    cur: Any,
    *,
    brand_id: str,
    window_size: str,
    window_start: datetime,
) -> BaselineStats:
    """Query 14-day baseline for (brand_id, window_size) prior to window_start."""
    lookback_start = window_start - timedelta(days=14)
    cur.execute(
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(AVG(volume), 2.0) AS mean_vol,
            COALESCE(STDDEV_POP(volume), 2.0) AS std_vol,
            COALESCE(AVG(neg_share), 0.15) AS mean_neg,
            COALESCE(STDDEV_POP(neg_share), 0.15) AS std_neg
        FROM brand_metrics
        WHERE brand_id = %s
          AND window_size = %s
          AND window_start >= %s
          AND window_start < %s;
        """,
        (brand_id, window_size, lookback_start, window_start),
    )
    row = cur.fetchone()
    if not row or int(row["cnt"]) < 3:
        return BaselineStats()
    return BaselineStats(
        mean_vol=float(row["mean_vol"]),
        std_vol=max(float(row["std_vol"]), 1.0),
        mean_neg=float(row["mean_neg"]),
        std_neg=max(float(row["std_neg"]), 0.05),
    )


def aggregate_brand_windows(
    conn: Any,
    touched: Iterable[Tuple[str, datetime]],
    *,
    window_sizes: Sequence[str] = DEFAULT_WINDOW_SIZES,
) -> List[Dict[str, Any]]:
    """Recompute and upsert ``brand_metrics`` for all touched (brand_id, created_at) pairs.

    Returns the list of upserted metric dicts (useful for downstream alert evaluation).
    """
    buckets: set[Tuple[str, str, datetime]] = set()
    for brand_id, created_at in touched:
        if not brand_id or created_at is None:
            continue
        for wsize in window_sizes:
            buckets.add((brand_id, wsize, align_window_start(created_at, wsize)))

    if not buckets:
        return []

    from psycopg2.extras import RealDictCursor

    upserted: List[Dict[str, Any]] = []
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        for brand_id, wsize, wstart in sorted(buckets, key=lambda x: (x[2], x[0], x[1])):
            wend = wstart + timedelta(seconds=WINDOW_SECONDS[wsize])
            cur.execute(
                """
                SELECT
                    COUNT(*)::int AS volume,
                    COALESCE(
                        AVG(CASE WHEN ps.sentiment_label = 'negative' OR ps.neg_prob >= %s THEN 1.0 ELSE 0.0 END),
                        0.0
                    )::real AS neg_share,
                    COUNT(*) FILTER (WHERE ps.crs >= %s)::int AS n_high,
                    COALESCE(MAX(ps.crs), 0.0)::real AS max_crs,
                    COALESCE(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ps.crs), 0.0)::real AS p90_crs,
                    COUNT(DISTINCT COALESCE(NULLIF(rp.author_id, ''), rp.author_name, ps.post_id))::int AS unique_authors,
                    COUNT(DISTINCT ps.platform)::int AS platform_count
                FROM posts_scored ps
                LEFT JOIN raw_posts rp ON rp.post_id = ps.post_id
                WHERE ps.brand_id = %s
                  AND ps.created_at >= %s
                  AND ps.created_at < %s;
                """,
                (NEGATIVE_PROB_THRESHOLD, HIGH_RISK_CRS_THRESHOLD, brand_id, wstart, wend),
            )
            agg = cur.fetchone()
            volume = int(agg["volume"]) if agg else 0
            if volume == 0:
                continue

            baseline = _fetch_baseline(
                cur,
                brand_id=brand_id,
                window_size=wsize,
                window_start=wstart,
            )
            result = compute_bci(
                volume=volume,
                neg_share=float(agg["neg_share"]),
                n_high=int(agg["n_high"]),
                max_crs=float(agg["max_crs"]),
                unique_authors=int(agg["unique_authors"]),
                platform_count=int(agg["platform_count"]),
                baseline=baseline,
            )

            metric = {
                "brand_id": brand_id,
                "window_start": wstart,
                "window_size": wsize,
                "window_end": wend,
                "volume": volume,
                "neg_share": float(agg["neg_share"]),
                "n_high": int(agg["n_high"]),
                "max_crs": float(agg["max_crs"]),
                "p90_crs": float(agg["p90_crs"]),
                "unique_authors": int(agg["unique_authors"]),
                "platform_count": int(agg["platform_count"]),
                "bci": result.bci,
                "level": result.level,
                "anomaly_score": result.anomaly_score,
                "is_anomaly": result.is_anomaly,
            }

            cur.execute(
                """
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
                """,
                metric,
            )
            upserted.append(metric)

    conn.commit()
    return upserted
