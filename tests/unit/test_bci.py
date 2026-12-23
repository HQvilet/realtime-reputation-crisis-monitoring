"""Unit tests for Brand Crisis Index (BCI) calculation and window alignment."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.scoring.bci import (
    BaselineStats,
    align_window_start,
    bci_level,
    compute_bci,
)


def test_align_window_start_floors_to_window_boundary():
    ts = datetime(2026, 12, 12, 10, 17, 43, tzinfo=timezone.utc)
    assert align_window_start(ts, "5m") == datetime(2026, 12, 12, 10, 15, 0, tzinfo=timezone.utc)
    assert align_window_start(ts, "15m") == datetime(2026, 12, 12, 10, 15, 0, tzinfo=timezone.utc)
    assert align_window_start(ts, "60m") == datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
    assert align_window_start(ts, "24h") == datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc)


def test_bci_level_thresholds():
    assert bci_level(0.0) == 0
    assert bci_level(24.9) == 0
    assert bci_level(25.0) == 1
    assert bci_level(49.9) == 1
    assert bci_level(50.0) == 2
    assert bci_level(69.9) == 2
    assert bci_level(70.0) == 3
    assert bci_level(84.9) == 3
    assert bci_level(85.0) == 4
    assert bci_level(100.0) == 4


def test_compute_bci_zero_volume_returns_zero():
    res = compute_bci(
        volume=0,
        neg_share=0.0,
        n_high=0,
        max_crs=0.0,
        unique_authors=0,
        platform_count=0,
    )
    assert res.bci == 0.0
    assert res.level == 0
    assert res.is_anomaly is False


def test_compute_bci_maximal_spike_reaches_100():
    baseline = BaselineStats(mean_vol=2.0, std_vol=2.0, mean_neg=0.1, std_neg=0.1)
    res = compute_bci(
        volume=20,  # z = 9.0 -> a_vol = 1.0
        neg_share=0.9,  # neg_z = 8.0 -> a_neg = 1.0
        n_high=6,  # -> a_crit = 1.0
        max_crs=92.0,
        unique_authors=25,
        platform_count=4,  # -> a_diff = 1.0
        baseline=baseline,
    )
    assert res.a_vol == pytest.approx(1.0)
    assert res.a_neg == pytest.approx(1.0)
    assert res.a_crit == pytest.approx(1.0)
    assert res.a_diff == pytest.approx(1.0)
    assert res.bci == pytest.approx(100.0)
    assert res.level == 4
    assert res.is_anomaly is True


def test_single_isolated_negative_post_stays_normal_with_laplace_smoothing():
    res = compute_bci(
        volume=1,
        neg_share=1.0,
        n_high=0,
        max_crs=45.0,
        unique_authors=1,
        platform_count=1,
    )
    assert res.bci < 25.0
    assert res.level == 0
    assert res.is_anomaly is False


def test_signal_adaptive_bci_deduplicates_clusters_and_adapts_platforms():
    baseline = BaselineStats(mean_vol=2.0, std_vol=2.0, mean_neg=0.1, std_neg=0.1)
    # Syndicated news: 20 articles from only 2 unique story clusters on 1 active platform
    res = compute_bci(
        volume=20,
        neg_share=0.8,
        n_high=10,
        max_crs=80.0,
        unique_authors=20,
        platform_count=1,
        baseline=baseline,
        unique_clusters=2,
        high_risk_clusters=2,
        active_platforms=1,
    )
    # effective_vol = 0.7*2 + 0.3*20 = 7.4 -> z = (7.4 - 2.0)/2.0 = 2.7 -> a_vol = 0.54
    assert res.a_vol == pytest.approx(0.54)
    # effective_n_high = 2 -> a_crit = 2/5 = 0.4
    assert res.a_crit == pytest.approx(0.4)
    # active_platforms=1 -> platform_ratio = 1.0 -> a_diff = 0.5*1.0 + 0.5*1.0 = 1.0
    assert res.a_diff == pytest.approx(1.0)


def test_signal_adaptive_bci_handles_missing_author_ids():
    res = compute_bci(
        volume=5,
        neg_share=0.6,
        n_high=1,
        max_crs=72.0,
        unique_authors=1,
        platform_count=1,
        active_platforms=1,
        has_author_ids=False,
    )
    assert res.a_diff == pytest.approx(1.0)
