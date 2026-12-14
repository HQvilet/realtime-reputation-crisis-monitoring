"""Unit tests for engagement snapshot propagation metrics (velocity & acceleration)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.scoring.propagation import (
    PriorSnapshot,
    PropagationBaseline,
    compute_propagation_metrics,
)


def test_first_snapshot_has_zero_velocity_and_acceleration():
    ts = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    metrics = compute_propagation_metrics(
        likes=10,
        comments=5,
        shares=2,
        scraped_at=ts,
        prior=None,
    )
    # E = 10 + 2*5 + 3*2 = 26
    assert metrics.engagement == pytest.approx(26.0)
    assert metrics.velocity == 0.0
    assert metrics.acceleration == 0.0
    assert metrics.velocity_norm == 0.0
    assert metrics.acceleration_norm == 0.0
    assert 0.0 < metrics.engagement_norm < 1.0


def test_second_snapshot_computes_velocity_and_positive_acceleration():
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=2)
    prior = PriorSnapshot(
        scraped_at=t0,
        likes=10,
        comments=0,
        shares=0,
        velocity=5.0,
    )
    # E0 = 10; E1 = 110 + 2*20 + 3*10 = 180 -> dE = 170 over 2h -> v1 = 85/h
    # a1 = max(0, 85 - 5) = 80
    metrics = compute_propagation_metrics(
        likes=110,
        comments=20,
        shares=10,
        scraped_at=t1,
        prior=prior,
    )
    assert metrics.engagement == pytest.approx(180.0)
    assert metrics.velocity == pytest.approx(85.0)
    assert metrics.acceleration == pytest.approx(80.0)
    assert metrics.velocity_norm > 0.0
    assert metrics.acceleration_norm > 0.0


def test_empirical_percentile_baseline_used_when_sufficient_samples():
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=1)
    baseline = PropagationBaseline(
        engagements=tuple(float(i * 10) for i in range(1, 26)),
        velocities=tuple(float(i * 5) for i in range(1, 26)),
        accelerations=tuple(float(i * 2) for i in range(1, 26)),
    )
    prior = PriorSnapshot(scraped_at=t0, likes=0, comments=0, shares=0, velocity=10.0)
    metrics = compute_propagation_metrics(
        likes=100,
        comments=0,
        shares=0,
        scraped_at=t1,
        prior=prior,
        baseline=baseline,
    )
    # velocity = 100 (20/25 = 0.8), acceleration = 90 (> max 50 -> 1.0)
    assert metrics.velocity_norm == pytest.approx(20 / 25)
    assert metrics.acceleration_norm == pytest.approx(1.0)
    assert metrics.engagement_norm == pytest.approx(10 / 25)
    assert metrics.has_velocity is True
    assert metrics.has_acceleration is True
    assert metrics.is_estimated_velocity is False


def test_single_snapshot_estimates_initial_velocity_from_post_age():
    created = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    # 5 minutes after creation -> floored to 15m (0.25h)
    scraped_fresh = created + timedelta(minutes=5)
    # 10 hours after creation -> actual age 10h
    scraped_old = created + timedelta(hours=10)

    # E = 100 + 2*20 + 3*10 = 170
    fresh = compute_propagation_metrics(
        likes=100, comments=20, shares=10, scraped_at=scraped_fresh, created_at=created
    )
    old = compute_propagation_metrics(
        likes=100, comments=20, shares=10, scraped_at=scraped_old, created_at=created
    )

    assert fresh.velocity == pytest.approx(170.0 / 0.25)
    assert old.velocity == pytest.approx(170.0 / 10.0)
    assert fresh.velocity_norm > old.velocity_norm
    assert fresh.has_velocity is True
    assert fresh.has_acceleration is False
    assert fresh.is_estimated_velocity is True
    assert fresh.acceleration == 0.0


def test_single_snapshot_with_equal_timestamps_disables_velocity():
    ts = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    metrics = compute_propagation_metrics(
        likes=50, comments=10, shares=5, scraped_at=ts, created_at=ts
    )
    assert metrics.has_velocity is False
    assert metrics.has_acceleration is False
    assert metrics.velocity == 0.0
    assert metrics.velocity_norm == 0.0
