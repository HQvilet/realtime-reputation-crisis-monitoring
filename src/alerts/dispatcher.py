"""Crisis alert evaluation, anti-flapping state machine, and dispatching."""

from __future__ import annotations

import json
import logging
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from src.config import settings

logger = logging.getLogger(__name__)

LEVEL_LABELS: Dict[int, str] = {
    0: "Normal",
    1: "Watch",
    2: "Notice",
    3: "Critical",
    4: "Emergency",
}


@dataclass(frozen=True)
class AlertDecision:
    """Result of evaluating a brand's current BCI against open alert state."""

    action: str  # "create", "escalate", "resolve", "hold", "none"
    level: int
    bci: float
    reason: str


def evaluate_alert_transition(
    *,
    bci: float,
    level: int,
    open_alert: Optional[Mapping[str, Any]],
    last_above_threshold_at: Optional[datetime],
    now: datetime,
    min_level: int = 1,
    cooldown_minutes: int = 60,
) -> AlertDecision:
    """Pure state-machine transition for brand alerts with anti-flapping."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    if level >= min_level:
        if open_alert is None:
            return AlertDecision(
                action="create",
                level=level,
                bci=bci,
                reason=f"BCI {bci:.1f} reached level {level} ({LEVEL_LABELS.get(level, level)})",
            )
        open_level = int(open_alert.get("level", 0))
        if level > open_level:
            return AlertDecision(
                action="escalate",
                level=level,
                bci=bci,
                reason=f"Escalated from level {open_level} to {level} (BCI {bci:.1f})",
            )
        return AlertDecision(
            action="hold",
            level=open_level,
            bci=bci,
            reason=f"Ongoing alert at level {open_level} (current level {level})",
        )

    # Current level is below min_level
    if open_alert is None:
        return AlertDecision(action="none", level=level, bci=bci, reason="Normal")

    if last_above_threshold_at is not None:
        ref = (
            last_above_threshold_at.replace(tzinfo=timezone.utc)
            if last_above_threshold_at.tzinfo is None
            else last_above_threshold_at.astimezone(timezone.utc)
        )
        if now - ref >= timedelta(minutes=cooldown_minutes):
            return AlertDecision(
                action="resolve",
                level=level,
                bci=bci,
                reason=f"BCI stayed below level {min_level} for >= {cooldown_minutes}m",
            )

    return AlertDecision(
        action="hold",
        level=int(open_alert.get("level", 0)),
        bci=bci,
        reason="Anti-flapping cooldown active",
    )


def _extract_top_crisis_and_posts(
    cur: Any,
    *,
    brand_id: str,
    window_start: datetime,
    window_end: datetime,
) -> Tuple[str, List[str]]:
    cur.execute(
        """
        SELECT post_id, crs, crisis_type
        FROM posts_scored
        WHERE brand_id = %s
          AND created_at >= %s
          AND created_at < %s
        ORDER BY crs DESC, created_at DESC
        LIMIT 25;
        """,
        (brand_id, window_start, window_end),
    )
    rows = cur.fetchall()
    top_post_ids = [str(r["post_id"]) for r in rows[:5]]
    counts: Dict[str, int] = {}
    for row in rows:
        ctypes = row.get("crisis_type") or []
        if isinstance(ctypes, str):
            try:
                ctypes = json.loads(ctypes)
            except json.JSONDecodeError:
                ctypes = []
        for item in ctypes:
            if isinstance(item, dict):
                key = str(item.get("type") or item.get("crisis_type") or "").strip()
                if key:
                    counts[key] = counts.get(key, 0) + 1
    top_crisis = max(counts.items(), key=lambda kv: kv[1])[0] if counts else "none"
    return top_crisis, top_post_ids


def _build_summary(metric: Mapping[str, Any], top_crisis_type: str) -> str:
    level = int(metric.get("level", 0))
    label = LEVEL_LABELS.get(level, str(level))
    return (
        f"[Level {level} - {label}] {metric['brand_id']}: "
        f"BCI={float(metric['bci']):.1f}, "
        f"volume={int(metric['volume'])} (high_risk={int(metric['n_high'])}), "
        f"neg_share={float(metric['neg_share']) * 100:.0f}%, "
        f"top_crisis={top_crisis_type}"
    )


def _dispatch_webhook(webhook_url: str, event: Mapping[str, Any]) -> None:
    body = json.dumps(event, default=str).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        if resp.status >= 400:
            logger.warning("Alert webhook returned HTTP %s", resp.status)


def process_brand_alerts(
    conn: Any,
    metrics: Iterable[Mapping[str, Any]],
    *,
    target_window_size: str = "5m",
    min_level: Optional[int] = None,
    cooldown_minutes: Optional[int] = None,
    webhook_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Evaluate alerts for newly aggregated ``brand_metrics`` rows.

    Persists changes to ``alerts`` and optionally dispatches webhook notifications.
    """
    effective_min_level = settings.alert_min_level if min_level is None else min_level
    effective_cooldown = (
        settings.alert_cooldown_minutes if cooldown_minutes is None else cooldown_minutes
    )
    effective_webhook = settings.alert_webhook_url if webhook_url is None else webhook_url

    candidates = [m for m in metrics if m.get("window_size") == target_window_size]
    if not candidates:
        return []

    from psycopg2.extras import RealDictCursor

    dispatched: List[Dict[str, Any]] = []
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        for metric in candidates:
            brand_id = str(metric["brand_id"])
            cur.execute(
                """
                SELECT alert_id, level, bci, created_at
                FROM alerts
                WHERE brand_id = %s AND status = 'open'
                ORDER BY created_at DESC
                LIMIT 1;
                """,
                (brand_id,),
            )
            open_alert = cur.fetchone()

            cur.execute(
                """
                SELECT MAX(window_end) AS last_above
                FROM brand_metrics
                WHERE brand_id = %s
                  AND window_size = %s
                  AND level >= %s;
                """,
                (brand_id, target_window_size, effective_min_level),
            )
            last_above_row = cur.fetchone()
            last_above = last_above_row["last_above"] if last_above_row else None

            window_end = metric["window_end"]
            decision = evaluate_alert_transition(
                bci=float(metric["bci"]),
                level=int(metric["level"]),
                open_alert=open_alert,
                last_above_threshold_at=last_above,
                now=window_end,
                min_level=effective_min_level,
                cooldown_minutes=effective_cooldown,
            )

            if decision.action in {"create", "escalate"}:
                top_crisis, top_post_ids = _extract_top_crisis_and_posts(
                    cur,
                    brand_id=brand_id,
                    window_start=metric["window_start"],
                    window_end=metric["window_end"],
                )
                summary = _build_summary(metric, top_crisis)

                if decision.action == "create":
                    cur.execute(
                        """
                        INSERT INTO alerts (
                            brand_id, level, bci, top_crisis_type,
                            top_post_ids, summary, status, created_at
                        ) VALUES (
                            %s, %s, %s, %s, %s::jsonb, %s, 'open', NOW()
                        )
                        RETURNING alert_id, created_at;
                        """,
                        (
                            brand_id,
                            decision.level,
                            decision.bci,
                            top_crisis,
                            json.dumps(top_post_ids),
                            summary,
                        ),
                    )
                    inserted = cur.fetchone()
                    alert_id = str(inserted["alert_id"])
                else:
                    alert_id = str(open_alert["alert_id"])
                    cur.execute(
                        """
                        UPDATE alerts
                        SET level = %s,
                            bci = %s,
                            top_crisis_type = %s,
                            top_post_ids = %s::jsonb,
                            summary = %s
                        WHERE alert_id = %s;
                        """,
                        (
                            decision.level,
                            decision.bci,
                            top_crisis,
                            json.dumps(top_post_ids),
                            summary,
                            alert_id,
                        ),
                    )

                event = {
                    "action": decision.action,
                    "alert_id": alert_id,
                    "brand_id": brand_id,
                    "level": decision.level,
                    "bci": decision.bci,
                    "top_crisis_type": top_crisis,
                    "top_post_ids": top_post_ids,
                    "summary": summary,
                }
                dispatched.append(event)
                if effective_webhook:
                    try:
                        _dispatch_webhook(effective_webhook, event)
                    except Exception:
                        logger.exception("Failed to dispatch alert webhook for %s", brand_id)

            elif decision.action == "resolve" and open_alert is not None:
                cur.execute(
                    """
                    UPDATE alerts
                    SET status = 'resolved'
                    WHERE alert_id = %s;
                    """,
                    (str(open_alert["alert_id"]),),
                )
                dispatched.append(
                    {
                        "action": "resolve",
                        "alert_id": str(open_alert["alert_id"]),
                        "brand_id": brand_id,
                        "level": decision.level,
                        "bci": decision.bci,
                        "summary": decision.reason,
                    }
                )

    conn.commit()
    return dispatched
