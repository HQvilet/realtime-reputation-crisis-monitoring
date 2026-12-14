"""Crisis Risk Score (CRS) mathematics.

Implements the per-post scoring model documented in
``docs/data_architecture.md`` (section 5.1):

    C = 0.50*neg + 0.20*max(anger, disgust) + 0.30*severity_topic
    S = 0.70*author_reach + 0.30*verified
    P = 0.50*velocity + 0.25*acceleration + 0.25*engagement
    b = max(spam_prob, is_duplicate)
    CRS = min(100, 100 * (0.40*C + 0.25*S + 0.35*P) * M * (1 - 0.7*b))

plus the content gate (``neg_prob < 0.30`` caps CRS at 20) and the hard floor
(severe, high-confidence crisis from a trusted non-spam/non-duplicate source
``b < 0.5`` is forced to >= 70).

Everything here is pure Python so it can be unit-tested without Spark, ONNX or
a database.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Taxonomy weights from docs/system_components.md
SEVERITY_WEIGHTS: Dict[str, float] = {
    "product_safety": 1.0,
    "fraud": 1.0,
    "data_breach": 1.0,
    "legal": 0.9,
    "executive_scandal": 0.9,
    "discrimination": 0.8,
    "ethics_env": 0.7,
    "operational": 0.6,
    "product_quality": 0.5,
    "customer_service": 0.4,
    "pricing": 0.3,
    "other": 0.0,
}

CRISIS_TYPES: tuple[str, ...] = tuple(SEVERITY_WEIGHTS)

# Sensitive labels use a lower activation threshold to favour recall.
SENSITIVE_CRISIS_TYPES = frozenset(
    {"product_safety", "fraud", "data_breach", "legal"}
)

DEFAULT_CRISIS_THRESHOLD = 0.50
DEFAULT_SENSITIVE_THRESHOLD = 0.35

CONTENT_GATE_NEG_PROB = 0.30
CONTENT_GATE_CAP = 20.0
HARD_FLOOR_SEVERITY = 0.9
HARD_FLOOR_NEG_PROB = 0.75
HARD_FLOOR_REACH = 0.8
HARD_FLOOR_CRS = 70.0
SPAM_DUPLICATE_HARD_FLOOR_MAX = 0.50
SPAM_DUPLICATE_DISCOUNT_WEIGHT = 0.70
SINGLE_SNAPSHOT_ENGAGEMENT_FALLBACK_WEIGHT = 0.75

# Default author reach for anonymous posts (docs/data_architecture.md 4.2).
ANONYMOUS_AUTHOR_REACH = 0.2


def load_industry_multipliers(
    path: Optional[str | Path] = None,
) -> Tuple[float, Dict[str, float]]:
    """Load default and per-brand ``industry_multiplier`` overrides from JSON."""
    if not path:
        return 1.0, {}
    override_path = Path(path)
    if not override_path.is_file():
        return 1.0, {}
    try:
        data = json.loads(override_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load scoring overrides from %s (%s)", override_path, exc)
        return 1.0, {}
    if not isinstance(data, Mapping):
        return 1.0, {}
    default_mult = max(0.0, float(data.get("default_industry_multiplier", 1.0)))
    raw_map = data.get("industry_multipliers") or {}
    multipliers = {
        str(k).strip().lower(): max(0.0, float(v))
        for k, v in raw_map.items()
        if str(k).strip()
    } if isinstance(raw_map, Mapping) else {}
    return default_mult, multipliers


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def author_reach(followers: Optional[int | float]) -> float:
    """Map a follower count to [0, 1]; ``None`` uses the anonymous default."""
    if followers is None:
        return ANONYMOUS_AUTHOR_REACH
    try:
        count = max(0.0, float(followers))
    except (TypeError, ValueError):
        return ANONYMOUS_AUTHOR_REACH
    return _clip(math.log10(count + 1.0) / 6.0)


def raw_engagement(
    likes: Optional[int | float] = 0,
    comments: Optional[int | float] = 0,
    shares: Optional[int | float] = 0,
) -> float:
    """E = likes + 2*comments + 3*shares (shares weigh the most)."""

    def _value(item: Optional[int | float]) -> float:
        try:
            return max(0.0, float(item or 0))
        except (TypeError, ValueError):
            return 0.0

    return _value(likes) + 2.0 * _value(comments) + 3.0 * _value(shares)


def engagement_norm_proxy(engagement: float) -> float:
    """Fallback normalisation when no 14-day percentile baseline exists.

    Uses the same log scale as ``author_reach``: full score at ~1e6 weighted
    interactions. A real deployment should replace this with the percentile
    computed by the windowed scoring job; the value is still monotonic and
    bounded, so CRS stays comparable.
    """
    return _clip(math.log10(max(0.0, float(engagement)) + 1.0) / 6.0)


def resolve_thresholds(
    default: Optional[float] = None,
    sensitive: Optional[float] = None,
) -> Dict[str, float]:
    """Build a per-label activation threshold map."""
    default_value = DEFAULT_CRISIS_THRESHOLD if default is None else float(default)
    sensitive_value = (
        DEFAULT_SENSITIVE_THRESHOLD if sensitive is None else float(sensitive)
    )
    return {
        crisis_type: (
            sensitive_value if crisis_type in SENSITIVE_CRISIS_TYPES else default_value
        )
        for crisis_type in CRISIS_TYPES
    }


@dataclass(frozen=True)
class ActivatedCrisis:
    """One crisis label whose sigmoid probability passed its threshold."""

    crisis_type: str
    probability: float
    weight: float

    def as_dict(self) -> Dict[str, float | str]:
        return {
            "type": self.crisis_type,
            "prob": round(float(self.probability), 6),
            "weight": float(self.weight),
        }


def activate_crisis_types(
    crisis_probs: Mapping[str, float],
    thresholds: Optional[Mapping[str, float]] = None,
) -> List[ActivatedCrisis]:
    """Return the taxonomy labels activated by their per-label threshold."""
    if not crisis_probs:
        return []
    active_thresholds = thresholds or resolve_thresholds()
    activated: List[ActivatedCrisis] = []
    for crisis_type, probability in crisis_probs.items():
        weight = SEVERITY_WEIGHTS.get(crisis_type)
        if weight is None:
            continue
        threshold = float(active_thresholds.get(crisis_type, DEFAULT_CRISIS_THRESHOLD))
        probability = _clip(probability)
        if probability >= threshold:
            activated.append(
                ActivatedCrisis(
                    crisis_type=crisis_type,
                    probability=probability,
                    weight=weight,
                )
            )
    activated.sort(key=lambda item: (-item.weight, -item.probability))
    return activated


def severity_topic(activated: Iterable[ActivatedCrisis]) -> float:
    """max(weight of activated labels); 0.0 when nothing is activated."""
    return max((item.weight for item in activated), default=0.0)


@dataclass(frozen=True)
class CRSResult:
    """CRS plus the intermediate components, kept for auditability."""

    crs: float
    content_risk: float
    source_risk: float
    propagation_risk: float
    content_gated: bool
    hard_floor_applied: bool
    industry_multiplier: float = 1.0
    spam_duplicate_penalty: float = 0.0

    def as_dict(self) -> Dict[str, float | bool]:
        return {
            "crs": round(self.crs, 4),
            "content_risk": round(self.content_risk, 6),
            "source_risk": round(self.source_risk, 6),
            "propagation_risk": round(self.propagation_risk, 6),
            "content_gated": self.content_gated,
            "hard_floor_applied": self.hard_floor_applied,
            "industry_multiplier": round(self.industry_multiplier, 4),
            "spam_duplicate_penalty": round(self.spam_duplicate_penalty, 6),
        }


def compute_crs(
    *,
    neg_prob: float,
    anger_prob: float = 0.0,
    disgust_prob: float = 0.0,
    severity: float = 0.0,
    source_reach: float = ANONYMOUS_AUTHOR_REACH,
    verified: bool = False,
    velocity_norm: float = 0.0,
    acceleration_norm: float = 0.0,
    engagement_norm: float = 0.0,
    has_velocity: bool = True,
    has_acceleration: bool = True,
    industry_multiplier: float = 1.0,
    spam_prob: float = 0.0,
    is_duplicate: bool = False,
) -> CRSResult:
    """Compute the Crisis Risk Score for one post / brand pair."""
    neg_prob = _clip(neg_prob)
    anger_prob = _clip(anger_prob)
    disgust_prob = _clip(disgust_prob)
    severity = _clip(severity)
    source_reach = _clip(source_reach)
    velocity_norm = _clip(velocity_norm)
    acceleration_norm = _clip(acceleration_norm)
    engagement_norm = _clip(engagement_norm)
    multiplier = max(0.0, float(industry_multiplier))
    b = max(_clip(spam_prob), 1.0 if is_duplicate else 0.0)

    content_risk = (
        0.50 * neg_prob
        + 0.20 * max(anger_prob, disgust_prob)
        + 0.30 * severity
    )
    source_risk = 0.70 * source_reach + 0.30 * (1.0 if verified else 0.0)
    if has_velocity and has_acceleration:
        propagation_risk = (
            0.50 * velocity_norm
            + 0.25 * acceleration_norm
            + 0.25 * engagement_norm
        )
    elif has_velocity:
        # Single snapshot with estimated v0 (no acceleration yet):
        # redistribute the 0.25 acceleration weight in 2:1 ratio.
        propagation_risk = (2.0 / 3.0) * velocity_norm + (1.0 / 3.0) * engagement_norm
    else:
        # Single snapshot without trustworthy created_at: conservative
        # engagement-only fallback.
        propagation_risk = SINGLE_SNAPSHOT_ENGAGEMENT_FALLBACK_WEIGHT * engagement_norm

    raw = min(
        100.0,
        100.0
        * (0.40 * content_risk + 0.25 * source_risk + 0.35 * propagation_risk)
        * multiplier
        * (1.0 - SPAM_DUPLICATE_DISCOUNT_WEIGHT * b),
    )

    content_gated = neg_prob < CONTENT_GATE_NEG_PROB
    if content_gated:
        raw = min(raw, CONTENT_GATE_CAP)

    hard_floor_applied = (
        severity >= HARD_FLOOR_SEVERITY
        and neg_prob >= HARD_FLOOR_NEG_PROB
        and (verified or source_reach >= HARD_FLOOR_REACH)
        and b < SPAM_DUPLICATE_HARD_FLOOR_MAX
    )
    if hard_floor_applied:
        raw = max(raw, HARD_FLOOR_CRS)

    return CRSResult(
        crs=max(0.0, min(100.0, raw)),
        content_risk=content_risk,
        source_risk=source_risk,
        propagation_risk=propagation_risk,
        content_gated=content_gated,
        hard_floor_applied=hard_floor_applied,
        industry_multiplier=multiplier,
        spam_duplicate_penalty=b,
    )


def crisis_payload(activated: Sequence[ActivatedCrisis]) -> List[Dict[str, float | str]]:
    """Serialize activated labels for the ``posts_scored.crisis_type`` JSONB."""
    return [item.as_dict() for item in activated]
