import json
from types import SimpleNamespace

import pytest

from src.streaming.spark_job import (
    InvalidStreamMessage,
    _scored_values,
    _snapshot_values,
    decode_raw_mention,
    link_raw_mention,
)


def valid_message():
    return {
        "post_id": "news-123",
        "platform": "news",
        "url": "https://example.test/article",
        "text": "VinFast công bố sản phẩm mới",
        "brand_query": "VinFast",
        "created_at": "2026-11-29T14:30:00Z",
        "scraped_at": "2026-11-29T14:32:15Z",
        "source": {"adapter": "test", "record_id": "123"},
    }


def test_decode_raw_mention_accepts_canonical_payload():
    payload = valid_message()

    decoded = decode_raw_mention(json.dumps(payload))

    assert decoded == payload


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not-json", "not valid JSON"),
        ("[]", "JSON object"),
        (json.dumps({**valid_message(), "post_id": "  "}), "post_id"),
        (json.dumps({**valid_message(), "created_at": "yesterday"}), "created_at"),
    ],
)
def test_decode_raw_mention_rejects_invalid_payloads(raw, message):
    with pytest.raises(InvalidStreamMessage, match=message):
        decode_raw_mention(raw)


def test_link_raw_mention_serializes_target_link_without_scoring_fields():
    entity = SimpleNamespace(
        brand_id="vinfast",
        matched_mention="VinFast",
        span=(0, 7),
        link_confidence=0.98,
        status=SimpleNamespace(value="auto_linked"),
        match_tier="exact",
        pattern_type="canonical",
        contextual_cues_found=[],
    )
    target = SimpleNamespace(
        brand_id="vinfast",
        canonical_name="VinFast",
        role="primary",
        target_text="[E] VinFast [/E] công bố sản phẩm mới",
        link_confidence=0.98,
        is_multi_brand=False,
        all_mentioned_brands=["vinfast"],
    )
    result = SimpleNamespace(
        normalized_text="vinfast công bố sản phẩm mới",
        entities=[entity],
        target_records=[target],
    )

    linked = link_raw_mention(valid_message(), SimpleNamespace(link_entities=lambda _: result))

    assert linked["clean_text"] == result.normalized_text
    assert "neg_prob" not in linked
    assert json.loads(linked["entity_links_json"]) == [
        {
            "brand_id": "vinfast",
            "canonical_name": "VinFast",
            "role": "primary",
            "target_text": target.target_text,
            "link_confidence": 0.98,
            "is_multi_brand": False,
            "all_mentioned_brands": ["vinfast"],
            "entity_details": [
                {
                    "matched_mention": "VinFast",
                    "span": [0, 7],
                    "confidence": 0.98,
                    "status": "auto_linked",
                    "tier": "exact",
                    "pattern_type": "canonical",
                    "contextual_cues": [],
                }
            ],
        }
    ]


def test_scored_and_snapshot_values_preserve_dedup_and_propagation_fields():
    record = {
        "post_id": "news-123",
        "platform": "news",
        "url": "https://example.test/article",
        "lang": "vi",
        "created_at": "2026-11-29T14:30:00Z",
        "scraped_at": "2026-11-29T14:32:15Z",
    }
    link = {"brand_id": "vinfast", "role": "primary", "link_confidence": 0.95}
    analysis = {
        "neg_prob": 0.8,
        "emotion_probs": {"anger": 0.6, "disgust": 0.2},
        "sentiment_label": "negative",
        "topics": [{"topic": "product_safety", "source": "crisis_taxonomy", "score": 0.9}],
        "aspects": [{"aspect": "product_safety", "term": "lỗi pin", "span": [0, 7], "opinion_span": "nghiêm trọng", "sentiment": "negative", "confidence": 0.87}],
        "crisis_type": [],
        "severity_topic": 0.9,
        "spam_prob": 0.1,
        "is_duplicate": True,
        "cluster_id": "dup_abc123",
        "brands": {"vinfast": {"crs": 25.0}},
        "sentiment_probs": {"negative": 0.8},
        "crisis_probs": {},
        "model_version": "test/v1",
        "engagement_snapshot": {
            "likes": 12,
            "comments": 3,
            "shares": 1,
            "followers": 500,
            "verified": False,
            "velocity": 14.5,
            "acceleration": 4.2,
        },
    }

    scored = _scored_values(record, link, analysis)
    snap = _snapshot_values(record, analysis)

    assert len(scored) == 25
    assert json.loads(scored[13])[0]["topic"] == "product_safety"
    assert json.loads(scored[14])[0]["aspect"] == "product_safety"
    assert scored[18] is True
    assert scored[19] == "dup_abc123"
    assert snap is not None
    assert snap[0] == "news-123"
    assert snap[2:5] == (12, 3, 1)
    assert snap[7:9] == (14.5, 4.2)
