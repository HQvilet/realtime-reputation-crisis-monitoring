"""Unit tests for alert state transitions and anti-flapping."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.alerts.dispatcher import (
    _extract_top_crisis_and_posts,
    evaluate_alert_transition,
)


def test_creates_alert_when_level_reaches_threshold_and_none_open():
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    decision = evaluate_alert_transition(
        bci=55.0,
        level=2,
        open_alert=None,
        last_above_threshold_at=now,
        now=now,
        min_level=1,
    )
    assert decision.action == "create"
    assert decision.level == 2


def test_escalates_when_level_increases():
    now = datetime(2026, 12, 12, 12, 5, tzinfo=timezone.utc)
    decision = evaluate_alert_transition(
        bci=78.0,
        level=3,
        open_alert={"alert_id": "a1", "level": 2, "bci": 55.0},
        last_above_threshold_at=now,
        now=now,
        min_level=1,
    )
    assert decision.action == "escalate"
    assert decision.level == 3


def test_anti_flapping_holds_alert_before_60m_cooldown():
    now = datetime(2026, 12, 12, 12, 30, tzinfo=timezone.utc)
    last_above = now - timedelta(minutes=30)
    decision = evaluate_alert_transition(
        bci=10.0,
        level=0,
        open_alert={"alert_id": "a1", "level": 2, "bci": 55.0},
        last_above_threshold_at=last_above,
        now=now,
        min_level=1,
        cooldown_minutes=60,
    )
    assert decision.action == "hold"


def test_resolves_alert_after_60m_below_threshold():
    now = datetime(2026, 12, 12, 13, 5, tzinfo=timezone.utc)
    last_above = now - timedelta(minutes=65)
    decision = evaluate_alert_transition(
        bci=10.0,
        level=0,
        open_alert={"alert_id": "a1", "level": 2, "bci": 55.0},
        last_above_threshold_at=last_above,
        now=now,
        min_level=1,
        cooldown_minutes=60,
    )
    assert decision.action == "resolve"


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def execute(self, query, params):
        self.last_query = query
        self.last_params = params

    def fetchall(self):
        return self._rows


def test_extract_top_crisis_reads_canonical_type_key():
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    cursor = _FakeCursor(
        [
            {"post_id": "p1", "crs": 88.0, "crisis_type": [{"type": "product_safety", "prob": 0.91, "weight": 1.0}]},
            {"post_id": "p2", "crs": 81.0, "crisis_type": [{"type": "product_safety", "prob": 0.84, "weight": 1.0}, {"type": "legal", "prob": 0.62, "weight": 0.9}]},
            {"post_id": "p3", "crs": 74.0, "crisis_type": '[{"type": "legal", "prob": 0.70, "weight": 0.9}]'},
        ]
    )
    top_crisis, top_posts = _extract_top_crisis_and_posts(
        cursor,
        brand_id="vinfast",
        window_start=now - timedelta(minutes=5),
        window_end=now,
    )
    assert top_crisis == "product_safety"
    assert top_posts == ["p1", "p2", "p3"]


def test_extract_top_crisis_supports_legacy_crisis_type_key():
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    cursor = _FakeCursor(
        [
            {"post_id": "p1", "crs": 80.0, "crisis_type": [{"crisis_type": "fraud", "prob": 0.85}]},
        ]
    )
    top_crisis, top_posts = _extract_top_crisis_and_posts(
        cursor,
        brand_id="shopee",
        window_start=now - timedelta(minutes=5),
        window_end=now,
    )
    assert top_crisis == "fraud"
    assert top_posts == ["p1"]
