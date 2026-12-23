"""Unit tests for alert state transitions and anti-flapping."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.alerts.dispatcher import _extract_top_crisis_and_posts, evaluate_alert_transition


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


def test_extract_top_crisis_reads_type_key_from_posts_scored():
    class _FakeCur:
        def execute(self, sql, params):
            pass

        def fetchall(self):
            return [
                {"post_id": "p1", "crs": 80.0, "crisis_type": [{"type": "legal", "prob": 0.8}]},
                {"post_id": "p2", "crs": 75.0, "crisis_type": [{"type": "legal", "prob": 0.7}]},
                {"post_id": "p3", "crs": 65.0, "crisis_type": [{"type": "fraud", "prob": 0.6}]},
            ]

    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    top_crisis, top_posts = _extract_top_crisis_and_posts(
        _FakeCur(), brand_id="vng", window_start=now - timedelta(hours=1), window_end=now
    )
    assert top_crisis == "legal"
    assert top_posts == ["p1", "p2", "p3"]
