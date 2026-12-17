"""Unit tests for Streamlit dashboard query helpers (offline, no live DB)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.dashboard.queries import (
    _build_filters,
    choose_time_bucket,
    compute_since,
    fetch_alerts,
    fetch_aspect_distribution,
    fetch_kpis,
    fetch_topic_distribution,
)


class _FakeCursor:
    def __init__(self, responses):
        self._responses = list(responses)
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchone(self):
        return self._responses.pop(0)

    def fetchall(self):
        return self._responses.pop(0)


class _FakeConn:
    def __init__(self, responses):
        self.cur = _FakeCursor(responses)

    def cursor(self):
        return self.cur


def test_compute_since_and_time_bucket():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    since_24h = compute_since("24 giờ qua", now=now)
    assert since_24h == datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    assert compute_since("Toàn bộ", now=now) is None

    assert choose_time_bucket("1 giờ qua") == "minute"
    assert choose_time_bucket("24 giờ qua") == "hour"
    assert choose_time_bucket("1 năm qua") == "day"


def test_build_filters_handles_brand_and_time():
    since = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    where_all, params_all = _build_filters(brand_id="ALL", since=None)
    assert where_all == ""
    assert params_all == []

    where_one, params_one = _build_filters(brand_id="vinfast", since=since)
    assert "ps.brand_id = %s" in where_one
    assert "ps.created_at >= %s" in where_one
    assert params_one == ["vinfast", since]


def test_fetch_kpis_formats_metrics():
    conn = _FakeConn(
        [
            (120, 8, 42.567, 0.375, 14.23),
            (61.4, 2),
            (3,),
        ]
    )
    kpis = fetch_kpis(conn, brand_id="vinfast", window_size="5m")
    assert kpis["total_scored"] == 120
    assert kpis["high_risk_count"] == 8
    assert kpis["avg_crs"] == pytest.approx(42.57)
    assert kpis["neg_share"] == pytest.approx(37.5)
    assert kpis["p95_lag_sec"] == pytest.approx(14.2)
    assert kpis["current_bci"] == pytest.approx(61.4)
    assert kpis["current_level"] == 2
    assert kpis["open_alerts"] == 3


def test_fetch_alerts_maps_rows():
    ts = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
    conn = _FakeConn(
        [
            [
                ("uuid-1", ts, "vinfast", 3, 74.2, "product_safety", "open", "Summary", None, None),
            ]
        ]
    )
    rows = fetch_alerts(conn, brand_id="vinfast", status="open")
    assert len(rows) == 1
    assert rows[0]["alert_id"] == "uuid-1"
    assert rows[0]["level"] == 3
    assert rows[0]["bci"] == pytest.approx(74.2)
    assert rows[0]["status"] == "open"


def test_fetch_aspect_and_topic_distributions():
    conn_asp = _FakeConn(
        [
            [
                ("product_safety", "negative", 14),
                ("delivery_operations", "positive", 6),
                (None, "neutral", 2),
            ]
        ]
    )
    aspects = fetch_aspect_distribution(conn_asp, brand_id="vinfast")
    assert aspects == [
        {"aspect": "product_safety", "sentiment": "negative", "count": 14},
        {"aspect": "delivery_operations", "sentiment": "positive", "count": 6},
    ]

    conn_top = _FakeConn(
        [
            [
                ("#vinfast", "hashtag", 20),
                ("thu hồi xe", "keyphrase", 9),
                (None, "keyphrase", 1),
            ]
        ]
    )
    topics = fetch_topic_distribution(conn_top, brand_id="vinfast")
    assert topics == [
        {"topic": "#vinfast", "source": "hashtag", "count": 20},
        {"topic": "thu hồi xe", "source": "keyphrase", "count": 9},
    ]
