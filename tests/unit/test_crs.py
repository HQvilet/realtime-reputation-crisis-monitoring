"""Unit tests for CRS mathematics and crisis-label activation."""

from __future__ import annotations

import pytest

from src.scoring.crs import (
    CRISIS_TYPES,
    SEVERITY_WEIGHTS,
    activate_crisis_types,
    author_reach,
    compute_crs,
    crisis_payload,
    engagement_norm_proxy,
    raw_engagement,
    resolve_thresholds,
    severity_topic,
)


def test_severity_weights_match_documented_taxonomy():
    assert len(CRISIS_TYPES) == 12
    assert SEVERITY_WEIGHTS["product_safety"] == 1.0
    assert SEVERITY_WEIGHTS["legal"] == 0.9
    assert SEVERITY_WEIGHTS["financial_risk"] == 0.8


def test_sensitive_labels_use_a_lower_threshold():
    thresholds = resolve_thresholds(default=0.6, sensitive=0.3)
    assert thresholds["fraud"] == 0.3
    assert thresholds["product_quality"] == 0.6


def test_activation_filters_below_threshold_and_sorts_by_weight():
    probabilities = {
        "product_safety": 0.10,
        "legal": 0.40,
        "pricing": 0.55,
        "financial_risk": 0.99,
    }
    activated = activate_crisis_types(
        probabilities, thresholds=resolve_thresholds(default=0.5, sensitive=0.35)
    )
    assert [item.crisis_type for item in activated] == ["legal", "financial_risk", "pricing"]
    assert severity_topic(activated) == 0.9
    assert crisis_payload(activated)[0] == {"type": "legal", "prob": 0.4, "weight": 0.9}


def test_no_activated_label_means_zero_severity():
    activated = activate_crisis_types({"fraud": 0.1}, thresholds={"fraud": 0.35})
    assert activated == []
    assert severity_topic(activated) == 0.0


def test_author_reach_is_clipped_and_handles_anonymous_posts():
    assert author_reach(None) == 0.2
    assert author_reach(0) == 0.0
    assert author_reach(1_000_000) == pytest.approx(1.0)
    assert author_reach(10) == pytest.approx(1.0414 / 6, rel=1e-3)


def test_raw_engagement_weights_shares_most():
    assert raw_engagement(1, 2, 3) == 1 + 4 + 9
    assert raw_engagement(None, None, None) == 0.0
    assert 0.0 <= engagement_norm_proxy(raw_engagement(10, 5, 2)) <= 1.0


def test_crs_formula_matches_documentation_when_all_signals_are_maximal():
    result = compute_crs(
        neg_prob=1.0,
        anger_prob=1.0,
        disgust_prob=1.0,
        severity=1.0,
        source_reach=1.0,
        verified=True,
        velocity_norm=1.0,
        acceleration_norm=1.0,
        engagement_norm=1.0,
    )
    assert result.content_risk == pytest.approx(1.0)
    assert result.source_risk == pytest.approx(1.0)
    assert result.propagation_risk == pytest.approx(1.0)
    assert result.crs == pytest.approx(100.0)


def test_content_gate_caps_non_negative_posts_at_20():
    result = compute_crs(
        neg_prob=0.10,
        anger_prob=1.0,
        disgust_prob=1.0,
        severity=1.0,
        source_reach=1.0,
        verified=True,
        velocity_norm=1.0,
        acceleration_norm=1.0,
        engagement_norm=1.0,
    )
    assert result.content_gated is True
    assert result.crs == pytest.approx(20.0)


def test_hard_floor_promotes_severe_high_confidence_crisis_from_trusted_source():
    result = compute_crs(
        neg_prob=0.80,
        anger_prob=0.6,
        disgust_prob=0.4,
        severity=0.9,
        source_reach=0.5,
        verified=True,
        engagement_norm=0.0,
    )
    assert result.hard_floor_applied is True
    assert result.crs == pytest.approx(70.0)


def test_hard_floor_requires_trusted_source():
    result = compute_crs(
        neg_prob=0.80,
        severity=0.9,
        source_reach=0.2,
        verified=False,
    )
    assert result.hard_floor_applied is False
    assert result.crs < 70.0


def test_propagation_weight_redistribution_for_single_snapshot():
    with_v0 = compute_crs(
        neg_prob=0.6,
        severity=0.5,
        source_reach=0.3,
        velocity_norm=0.6,
        engagement_norm=0.3,
        has_velocity=True,
        has_acceleration=False,
    )
    # P = (2/3)*0.6 + (1/3)*0.3 = 0.5
    assert with_v0.propagation_risk == pytest.approx(0.5)

    engagement_only = compute_crs(
        neg_prob=0.6,
        severity=0.5,
        source_reach=0.3,
        velocity_norm=0.9,
        engagement_norm=0.4,
        has_velocity=False,
        has_acceleration=False,
    )
    # P = 0.75 * 0.4 = 0.30 (ignores velocity_norm when has_velocity=False)
    assert engagement_only.propagation_risk == pytest.approx(0.30)


def test_signal_adaptive_crs_for_news_without_engagement():
    # Without engagement or story velocity, C and S are renormalized (5/6, 1/6)
    res = compute_crs(
        neg_prob=0.9,
        anger_prob=0.8,
        severity=0.8,
        source_reach=0.9,
        verified=True,
        has_engagement=False,
    )
    # C = 0.5*0.9 + 0.2*0.8 + 0.3*0.8 = 0.85; S = 0.7*0.9 + 0.3*1.0 = 0.93
    expected = 100.0 * ((0.50 / 0.60) * 0.85 + (0.10 / 0.60) * 0.93)
    assert res.propagation_risk == pytest.approx(0.0)
    assert res.crs == pytest.approx(expected, rel=1e-4)
    assert res.crs > 70.0


def test_signal_adaptive_crs_uses_story_velocity_and_source_tier():
    res = compute_crs(
        neg_prob=0.8,
        severity=0.9,
        source_tier=0.85,
        verified=False,
        has_engagement=False,
        has_velocity=False,
        has_story_velocity=True,
        story_velocity_norm=0.7,
    )
    assert res.propagation_risk == pytest.approx(0.7)
    assert res.hard_floor_applied is True
    assert res.crs >= 70.0
