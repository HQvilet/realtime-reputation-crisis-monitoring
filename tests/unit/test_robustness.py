"""Robustness tests: poison-row isolation, retries, schema upgrade, alert sweeper."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import psycopg2
import pytest

from src.alerts.dispatcher import is_alert_stale, resolve_stale_alerts
from src.scoring.propagation import empirical_percentile, fetch_latest_snapshots
from src.streaming import spark_job
from src.streaming.spark_job import (
    FIELD_MAX_LENGTHS,
    InvalidStreamMessage,
    _fetch_recent_posts_for_dedup,
    _persist_items,
    _with_retries,
    decode_raw_mention,
    ensure_schema,
)


def _message(**overrides):
    base = {
        "post_id": "p1",
        "platform": "news",
        "url": "https://example.test/a",
        "text": "VinFast thu hồi xe",
        "created_at": "2026-12-01T00:00:00Z",
        "scraped_at": "2026-12-01T00:01:00Z",
    }
    base.update(overrides)
    return json.dumps(base)


# ---------------------------------------------------------------------------
# Input validation (#3)
# ---------------------------------------------------------------------------
def test_decode_strips_nul_characters_instead_of_poisoning_postgres():
    decoded = decode_raw_mention(
        _message(text="lỗi\x00 pin", author_name="A\x00B", source={"record_id": "x\x00y"})
    )
    assert decoded["text"] == "lỗi pin"
    assert decoded["author_name"] == "AB"
    assert decoded["source"]["record_id"] == "xy"


@pytest.mark.parametrize("field", sorted(FIELD_MAX_LENGTHS))
def test_decode_rejects_values_longer_than_the_column(field):
    too_long = "x" * (FIELD_MAX_LENGTHS[field] + 1)
    with pytest.raises(InvalidStreamMessage, match=field):
        decode_raw_mention(_message(**{field: too_long}))


def test_decode_accepts_values_exactly_at_the_limit():
    decoded = decode_raw_mention(_message(post_id="p" * FIELD_MAX_LENGTHS["post_id"]))
    assert len(decoded["post_id"]) == FIELD_MAX_LENGTHS["post_id"]


# ---------------------------------------------------------------------------
# Poison row isolation (#3)
# ---------------------------------------------------------------------------
class _FakeConnection:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _build(items):
    return {"raw_posts": list(items), "entities": [], "scored": [], "snapshots": []}


def test_bad_row_is_quarantined_and_good_rows_are_still_written():
    connection = _FakeConnection()
    written: list = []
    quarantined: list = []

    def apply(conn, rows):
        if "bad" in rows["raw_posts"]:
            raise psycopg2.errors.ForeignKeyViolation("unknown brand")
        written.extend(rows["raw_posts"])

    totals = _persist_items(
        connection,
        ["a", "b", "bad", "c"],
        build=_build,
        apply=apply,
        quarantine=lambda conn, item, exc: quarantined.append((item, type(exc).__name__)),
    )

    assert written == ["a", "b", "c"]
    assert quarantined == [("bad", "ForeignKeyViolation")]
    assert totals["raw_posts"] == 3
    assert totals["quarantined"] == 1
    assert connection.rollbacks >= 1


def test_build_errors_in_one_row_are_quarantined_too():
    connection = _FakeConnection()
    quarantined: list = []

    def build(items):
        if "broken" in items:
            raise KeyError("brand_id")
        return _build(items)

    totals = _persist_items(
        connection,
        ["ok", "broken"],
        build=build,
        apply=lambda conn, rows: None,
        quarantine=lambda conn, item, exc: quarantined.append(item),
    )
    assert quarantined == ["broken"]
    assert totals["quarantined"] == 1 and totals["raw_posts"] == 1


@pytest.mark.parametrize(
    "error",
    [
        psycopg2.OperationalError("connection lost"),
        psycopg2.errors.UndefinedColumn("column aspects does not exist"),
        RuntimeError("unexpected"),
    ],
)
def test_infrastructure_errors_are_not_quarantined(error):
    connection = _FakeConnection()
    quarantined: list = []

    def apply(conn, rows):
        raise error

    with pytest.raises(type(error)):
        _persist_items(
            connection,
            ["a", "b"],
            build=_build,
            apply=apply,
            quarantine=lambda conn, item, exc: quarantined.append(item),
        )
    assert quarantined == []
    assert connection.rollbacks == 1


# ---------------------------------------------------------------------------
# Retry helper (#4)
# ---------------------------------------------------------------------------
def test_with_retries_returns_after_transient_failures():
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("db hiccup")
        return "done"

    assert _with_retries(flaky, attempts=3, delay_seconds=1.0, sleep=sleeps.append) == "done"
    assert calls["n"] == 3
    assert sleeps == [1.0, 2.0]


def test_with_retries_raises_the_last_error_instead_of_swallowing_it():
    def always_fails():
        raise RuntimeError("bci broke")

    with pytest.raises(RuntimeError, match="bci broke"):
        _with_retries(always_fails, attempts=2, delay_seconds=0, sleep=lambda _: None)


# ---------------------------------------------------------------------------
# Dedup reference window (#7) and percentile (#6)
# ---------------------------------------------------------------------------
class _RecordingCursor:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.statements: list[tuple[str, tuple]] = []
        self.rowcount = 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self.statements.append((sql, params))

    def fetchall(self):
        return self.rows


class _RecordingConnection:
    def __init__(self, rows=()):
        self.cursor_obj = _RecordingCursor(rows)
        self.commits = 0

    def cursor(self, **kwargs):
        return self.cursor_obj

    def commit(self):
        self.commits += 1


def test_dedup_reference_posts_take_the_newest_rows_oldest_first():
    conn = _RecordingConnection(rows=[("p1", "text one"), ("p2", "text two")])
    result = _fetch_recent_posts_for_dedup(conn, hours=24, limit=2000)

    sql, params = conn.cursor_obj.statements[0]
    normalized = " ".join(sql.split()).lower()
    assert "order by scraped_at desc limit" in normalized  # newest N ...
    assert normalized.rstrip("; ").endswith("order by scraped_at asc")  # ... fed oldest-first
    assert params[1] == 2000
    assert result == [("p1", "text one"), ("p2", "text two")]


def test_zero_engagement_never_gets_a_high_percentile_from_a_mostly_zero_baseline():
    baseline = tuple([0.0] * 80 + [float(i) for i in range(1, 21)])
    assert empirical_percentile(0.0, baseline) == 0.0
    assert empirical_percentile(-5.0, baseline) == 0.0
    assert empirical_percentile(10.0, baseline) == pytest.approx(0.9)
    assert empirical_percentile(5.0, ()) == 0.0


# ---------------------------------------------------------------------------
# Deterministic replay (#4 support)
# ---------------------------------------------------------------------------
def test_fetch_latest_snapshots_can_exclude_the_snapshot_being_scored():
    conn = _RecordingConnection(rows=[])
    scraped = datetime(2026, 12, 1, 0, 1, tzinfo=timezone.utc)

    fetch_latest_snapshots(conn, ["p1", "p2"], before={"p1": scraped})

    sql, params = conn.cursor_obj.statements[0]
    assert "unnest" in sql and "e.scraped_at < q.before_ts" in sql
    ids, cutoffs = params
    assert ids == ["p1", "p2"]
    assert cutoffs[0] == scraped
    assert cutoffs[1] > scraped  # no bound known for p2 -> unrestricted


def test_fetch_latest_snapshots_without_before_keeps_the_original_query():
    conn = _RecordingConnection(rows=[])
    fetch_latest_snapshots(conn, ["p1"])
    sql, _ = conn.cursor_obj.statements[0]
    assert "ANY(%s)" in sql and "unnest" not in sql


# ---------------------------------------------------------------------------
# Alert sweeper (#5)
# ---------------------------------------------------------------------------
def test_is_alert_stale_respects_the_cooldown_boundary():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    assert is_alert_stale(now - timedelta(minutes=60), now, 60) is True
    assert is_alert_stale(now - timedelta(minutes=59), now, 60) is False
    assert is_alert_stale(datetime(2026, 12, 17, 11, 0), now, 60) is True  # naive == UTC


def test_sweeper_resolves_only_alerts_quiet_past_the_cooldown():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    rows = [
        {"alert_id": "a-old", "brand_id": "vinfast", "level": 3, "bci": 77.0,
         "last_activity": now - timedelta(minutes=90)},
        {"alert_id": "a-fresh", "brand_id": "grab", "level": 2, "bci": 55.0,
         "last_activity": now - timedelta(minutes=10)},
    ]
    conn = _RecordingConnection(rows=rows)

    resolved = resolve_stale_alerts(
        conn, now=now, min_level=1, cooldown_minutes=60
    )

    assert [event["alert_id"] for event in resolved] == ["a-old"]
    assert resolved[0]["action"] == "resolve" and resolved[0]["brand_id"] == "vinfast"
    updates = [s for s in conn.cursor_obj.statements if s[0].strip().startswith("UPDATE")]
    assert len(updates) == 1 and updates[0][1] == ("a-old",)
    assert conn.commits == 1


# ---------------------------------------------------------------------------
# Schema auto-upgrade (#9)
# ---------------------------------------------------------------------------
class _SchemaCursor:
    def __init__(self, executed, fail_substring):
        self.executed = executed
        self.fail_substring = fail_substring

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement):
        self.executed.append(" ".join(statement.split()))
        if self.fail_substring and self.fail_substring in statement:
            raise psycopg2.errors.FeatureNotSupported("compressed hypertable")


class _SchemaConnection:
    def __init__(self, fail_substring=None):
        self.executed: list[str] = []
        self.autocommit = False
        self.closed = False
        self.fail_substring = fail_substring

    def cursor(self):
        return _SchemaCursor(self.executed, self.fail_substring)

    def close(self):
        self.closed = True


def test_ensure_schema_adds_aspects_and_failed_posts(monkeypatch):
    conn = _SchemaConnection()
    monkeypatch.setattr(psycopg2, "connect", lambda dsn: conn)

    assert ensure_schema() is True
    joined = "\n".join(conn.executed)
    assert "ADD COLUMN IF NOT EXISTS aspects JSONB NOT NULL" in joined
    assert "CREATE TABLE IF NOT EXISTS failed_posts" in joined
    assert conn.autocommit is True and conn.closed is True


def test_ensure_schema_falls_back_to_nullable_aspects_column(monkeypatch):
    conn = _SchemaConnection(fail_substring="aspects JSONB NOT NULL")
    monkeypatch.setattr(psycopg2, "connect", lambda dsn: conn)

    assert ensure_schema() is True
    assert any("aspects JSONB DEFAULT" in s for s in conn.executed)


def test_ensure_schema_does_not_raise_when_postgres_is_unreachable(monkeypatch):
    def boom(dsn):
        raise psycopg2.OperationalError("down")

    monkeypatch.setattr(psycopg2, "connect", boom)
    assert ensure_schema() is False


def test_alert_sweeper_can_be_disabled(monkeypatch):
    # ``settings`` is a frozen dataclass, so swap in a stand-in object.
    stand_in = type("S", (), {"alert_sweep_interval_seconds": 0})()
    monkeypatch.setattr(spark_job, "settings", stand_in)
    assert spark_job._start_alert_sweeper() is None
