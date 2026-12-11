"""Risk scoring and alert aggregation."""

from src.scoring.crs import (
    CRISIS_TYPES,
    SEVERITY_WEIGHTS,
    ActivatedCrisis,
    CRSResult,
    activate_crisis_types,
    author_reach,
    compute_crs,
    crisis_payload,
    engagement_norm_proxy,
    raw_engagement,
    resolve_thresholds,
    severity_topic,
)

__all__ = [
    "CRISIS_TYPES",
    "SEVERITY_WEIGHTS",
    "ActivatedCrisis",
    "CRSResult",
    "activate_crisis_types",
    "author_reach",
    "compute_crs",
    "crisis_payload",
    "engagement_norm_proxy",
    "raw_engagement",
    "resolve_thresholds",
    "severity_topic",
]
