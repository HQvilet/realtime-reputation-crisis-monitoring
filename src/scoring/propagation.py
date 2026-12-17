"""Engagement snapshot tracking, velocity/acceleration math, and 14-day normalization."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.scoring.crs import engagement_norm_proxy, raw_engagement

MIN_DELTA_HOURS = 1.0 / 60.0  # floor at 1 minute to avoid tiny-interval spikes
MIN_INITIAL_AGE_HOURS = 0.25  # floor at 15 minutes for single-snapshot v0 estimation
MIN_PERCENTILE_SAMPLES = 20
VELOCITY_LOG_SCALE = 4.0  # 10^4 weighted interactions/hour -> 1.0 in cold-start proxy


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def velocity_norm_proxy(velocity: float) -> float:
    """Log10 proxy for engagement velocity (weighted engagements / hour)."""
    val = max(0.0, float(velocity))
    if val <= 0.0:
        return 0.0
    return _clip(math.log10(val + 1.0) / VELOCITY_LOG_SCALE)


def acceleration_norm_proxy(acceleration: float) -> float:
    """Log10 proxy for positive engagement acceleration."""
    val = max(0.0, float(acceleration))
    if val <= 0.0:
        return 0.0
    return _clip(math.log10(val + 1.0) / VELOCITY_LOG_SCALE)


def empirical_percentile(value: float, sorted_samples: Sequence[float]) -> float:
    """Empirical CDF rank in [0, 1] against a sorted 14-day baseline.

    A value of zero (or less) always maps to 0.0. Otherwise a baseline that is
    mostly zeros (news posts without likes/shares) would give a post with no
    engagement at all a high percentile, because ``bisect_right`` counts every
    tied zero as "below" it.
    """
    if not sorted_samples:
        return 0.0
    numeric = float(value)
    if numeric <= 0.0:
        return 0.0
    pos = bisect.bisect_right(sorted_samples, numeric)
    return _clip(pos / len(sorted_samples))


@dataclass(frozen=True)
class PriorSnapshot:
    """Most recent previously persisted snapshot for a post."""

    scraped_at: datetime
    likes: int = 0
    comments: int = 0
    shares: int = 0
    velocity: float = 0.0


@dataclass(frozen=True)
class PropagationBaseline:
    """Sorted 14-day samples used for empirical percentile normalization."""

    engagements: Tuple[float, ...] = ()
    velocities: Tuple[float, ...] = ()
    accelerations: Tuple[float, ...] = ()


@dataclass(frozen=True)
class PropagationMetrics:
    """Computed raw and normalized propagation signals for one post."""

    engagement: float
    velocity: float
    acceleration: float
    engagement_norm: float
    velocity_norm: float
    acceleration_norm: float
    has_velocity: bool = True
    has_acceleration: bool = True
    is_estimated_velocity: bool = False


def compute_propagation_metrics(
    *,
    likes: Optional[int | float],
    comments: Optional[int | float],
    shares: Optional[int | float],
    scraped_at: datetime,
    created_at: Optional[datetime] = None,
    prior: Optional[PriorSnapshot] = None,
    baseline: Optional[PropagationBaseline] = None,
) -> PropagationMetrics:
    """Compute velocity, acceleration, and normalized propagation components.

    When ``prior`` is absent (single snapshot), estimates initial velocity
    ``v0 = E / max(scraped_at - created_at, 15m)`` if ``created_at`` is strictly
    earlier than ``scraped_at``. Otherwise marks ``has_velocity=False`` so CRS
    can redistribute propagation weights cleanly.
    """
    current_eng = raw_engagement(likes, comments, shares)
    current_ts = _ensure_utc(scraped_at)

    velocity = 0.0
    acceleration = 0.0
    has_velocity = False
    has_acceleration = False
    is_estimated_velocity = False

    if prior is not None:
        prev_ts = _ensure_utc(prior.scraped_at)
        if current_ts > prev_ts:
            delta_hours = max(
                (current_ts - prev_ts).total_seconds() / 3600.0,
                MIN_DELTA_HOURS,
            )
            prev_eng = raw_engagement(prior.likes, prior.comments, prior.shares)
            velocity = max(0.0, (current_eng - prev_eng) / delta_hours)
            acceleration = max(0.0, velocity - max(0.0, float(prior.velocity)))
            has_velocity = True
            has_acceleration = True
    elif created_at is not None:
        created_ts = _ensure_utc(created_at)
        if current_ts > created_ts:
            age_hours = max(
                (current_ts - created_ts).total_seconds() / 3600.0,
                MIN_INITIAL_AGE_HOURS,
            )
            velocity = max(0.0, current_eng / age_hours)
            has_velocity = True
            is_estimated_velocity = True

    if baseline and len(baseline.engagements) >= MIN_PERCENTILE_SAMPLES:
        eng_norm = empirical_percentile(current_eng, baseline.engagements)
    else:
        eng_norm = engagement_norm_proxy(current_eng)

    if not has_velocity or velocity <= 0.0:
        vel_norm = 0.0
    elif baseline and len(baseline.velocities) >= MIN_PERCENTILE_SAMPLES:
        vel_norm = empirical_percentile(velocity, baseline.velocities)
    else:
        vel_norm = velocity_norm_proxy(velocity)

    if not has_acceleration or acceleration <= 0.0:
        acc_norm = 0.0
    elif baseline and len(baseline.accelerations) >= MIN_PERCENTILE_SAMPLES:
        acc_norm = empirical_percentile(acceleration, baseline.accelerations)
    else:
        acc_norm = acceleration_norm_proxy(acceleration)

    return PropagationMetrics(
        engagement=round(current_eng, 4),
        velocity=round(velocity, 4),
        acceleration=round(acceleration, 4),
        engagement_norm=round(eng_norm, 6),
        velocity_norm=round(vel_norm, 6),
        acceleration_norm=round(acc_norm, 6),
        has_velocity=has_velocity,
        has_acceleration=has_acceleration,
        is_estimated_velocity=is_estimated_velocity,
    )


def fetch_latest_snapshots(
    conn: Any,
    post_ids: Sequence[str],
    *,
    before: Optional[Mapping[str, datetime]] = None,
) -> Dict[str, PriorSnapshot]:
    """Fetch the latest ``engagement_snapshots`` row per post_id.

    When ``before`` maps ``post_id -> scraped_at``, only snapshots strictly
    older than that timestamp are considered. This keeps scoring deterministic
    when a micro-batch is replayed after a partial failure: the snapshot written
    by the first attempt must not be mistaken for the "previous" one.
    """
    unique_ids = [pid for pid in dict.fromkeys(str(p) for p in post_ids) if pid]
    if not unique_ids:
        return {}
    with conn.cursor() as cur:
        if before:
            far_future = datetime(9999, 12, 31, tzinfo=timezone.utc)
            cutoffs = [
                _ensure_utc(before[pid]) if pid in before else far_future
                for pid in unique_ids
            ]
            cur.execute(
                """
                SELECT DISTINCT ON (e.post_id)
                    e.post_id, e.scraped_at, e.likes, e.comments, e.shares,
                    COALESCE(e.velocity, 0.0)
                FROM engagement_snapshots e
                JOIN unnest(%s::text[], %s::timestamptz[]) AS q(post_id, before_ts)
                  ON e.post_id = q.post_id AND e.scraped_at < q.before_ts
                ORDER BY e.post_id, e.scraped_at DESC;
                """,
                (unique_ids, cutoffs),
            )
        else:
            cur.execute(
                """
                SELECT DISTINCT ON (post_id)
                    post_id, scraped_at, likes, comments, shares, COALESCE(velocity, 0.0)
                FROM engagement_snapshots
                WHERE post_id = ANY(%s)
                ORDER BY post_id, scraped_at DESC;
                """,
                (unique_ids,),
            )
        rows = cur.fetchall()
    return {
        str(row[0]): PriorSnapshot(
            scraped_at=_ensure_utc(row[1]),
            likes=int(row[2] or 0),
            comments=int(row[3] or 0),
            shares=int(row[4] or 0),
            velocity=float(row[5] or 0.0),
        )
        for row in rows
    }


def fetch_14d_propagation_baseline(
    conn: Any, *, now: Optional[datetime] = None, limit: int = 10000
) -> PropagationBaseline:
    """Load sorted 14-day engagement, velocity, and acceleration samples."""
    cutoff = _ensure_utc(now or datetime.now(timezone.utc)) - timedelta(days=14)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                (likes + 2 * comments + 3 * shares)::float AS engagement,
                COALESCE(velocity, 0.0)::float AS velocity,
                COALESCE(acceleration, 0.0)::float AS acceleration
            FROM engagement_snapshots
            WHERE scraped_at >= %s
            ORDER BY scraped_at DESC
            LIMIT %s;
            """,
            (cutoff, limit),
        )
        rows = cur.fetchall()
    if not rows:
        return PropagationBaseline()
    engs = sorted(max(0.0, float(r[0] or 0.0)) for r in rows)
    vels = sorted(max(0.0, float(r[1] or 0.0)) for r in rows if (r[1] or 0.0) > 0.0)
    accs = sorted(max(0.0, float(r[2] or 0.0)) for r in rows if (r[2] or 0.0) > 0.0)
    return PropagationBaseline(
        engagements=tuple(engs),
        velocities=tuple(vels),
        accelerations=tuple(accs),
    )


_UPSERT_ENGAGEMENT_SNAPSHOTS = """
INSERT INTO engagement_snapshots (
    post_id, scraped_at, likes, comments, shares,
    followers, verified, velocity, acceleration
) VALUES %s
ON CONFLICT (post_id, scraped_at) DO UPDATE SET
    likes = EXCLUDED.likes,
    comments = EXCLUDED.comments,
    shares = EXCLUDED.shares,
    followers = EXCLUDED.followers,
    verified = EXCLUDED.verified,
    velocity = EXCLUDED.velocity,
    acceleration = EXCLUDED.acceleration;
"""


def upsert_engagement_snapshots(
    cursor: Any, rows: Sequence[Tuple[Any, ...]], *, page_size: int = 100
) -> None:
    """Batch-upsert snapshot rows using psycopg2 ``execute_values``."""
    if not rows:
        return
    from psycopg2.extras import execute_values

    execute_values(cursor, _UPSERT_ENGAGEMENT_SNAPSHOTS, rows, page_size=page_size)
