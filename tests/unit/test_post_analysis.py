"""Tests for the post analysis orchestration (no Spark / no DB required)."""

from __future__ import annotations

import json

import pytest

from src.processing.crisis_classifier import ClassificationResult
from src.processing.post_analysis import PostAnalyzer
from src.streaming.spark_job import _SCORED_TEMPLATE, _scored_values


class FakeClassifier:
    """Deterministic stand-in for CrisisClassifier."""

    model_version = "test/fake"

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def classify(self, texts, *, batch_size: int = 16):
        self.batch_sizes.append(len(texts))
        return [self.classify_one(text) for text in texts]

    def classify_one(self, text: str) -> ClassificationResult:
        return ClassificationResult(
            sentiment_label="negative",
            sentiment_probs={"negative": 0.85, "neutral": 0.10, "positive": 0.05},
            neg_prob=0.85,
            emotion_probs={
                "anger": 0.70,
                "disgust": 0.55,
                "fear": 0.40,
                "sadness": 0.30,
                "joy": 0.01,
                "surprise": 0.10,
                "neutral": 0.20,
            },
            crisis_probs={
                "product_safety": 0.20,
                "fraud": 0.45,
                "data_breach": 0.05,
                "legal": 0.40,
                "executive_scandal": 0.10,
                "discrimination": 0.02,
                "ethics_env": 0.01,
                "operational": 0.15,
                "product_quality": 0.30,
                "customer_service": 0.25,
                "pricing": 0.10,
                "other": 0.50,
            },
            spam_prob=0.05,
            top_emotion="anger",
            top_crisis="other",
            model_version=self.model_version,
        )


def payload(**overrides):
    base = {
        "post_id": "news-1",
        "platform": "news",
        "url": "https://example.test/a",
        "text": "VinFast thu hồi xe điện do lỗi pin",
        "created_at": "2026-12-01T00:00:00Z",
        "scraped_at": "2026-12-01T00:01:00Z",
        "followers": 2_000_000,
        "verified": True,
        "likes": 100,
        "comments": 20,
        "shares": 10,
        "brand_query": "VinFast",
    }
    base.update(overrides)
    return base


def test_analyze_scores_the_default_brand_and_activates_crisis_labels():
    analyzer = PostAnalyzer(
        classifier=FakeClassifier(),
        use_linking=False,
        default_brand_id="vinfast",
    )

    scored = analyzer.analyze(payload())
    analysis = scored.analysis()

    assert [item.crisis_type for item in scored.activated] == [
        "fraud",
        "legal",
        "other",
    ]
    assert scored.severity == 1.0
    assert analysis["brands"].keys() == {"vinfast"}
    crs = analysis["brands"]["vinfast"]
    # fraud 1.0 + neg 0.85 + verified/reach 1.0 => hard floor condition holds,
    # and high single-snapshot initial velocity pushes raw CRS above 70.
    assert crs["hard_floor_applied"] is True
    assert crs["crs"] >= 70.0
    assert json.loads(scored.analysis_json())["model_version"] == "test/fake"


def test_analyze_without_linked_brand_produces_no_scores():
    analyzer = PostAnalyzer(classifier=FakeClassifier(), use_linking=False)
    scored = analyzer.analyze(payload())
    assert scored.brand_crs == {}
    assert scored.analysis()["brands"] == {}


def test_analyze_rejects_messages_without_post_id():
    analyzer = PostAnalyzer(classifier=FakeClassifier(), use_linking=False)
    with pytest.raises(Exception):
        analyzer.analyze(payload(post_id=""))


def test_flat_row_carries_linked_fields_and_analysis_json():
    analyzer = PostAnalyzer(
        classifier=FakeClassifier(),
        use_linking=False,
        default_brand_id="vinfast",
    )
    row = analyzer.analyze(payload()).flat_row()
    assert row["post_id"] == "news-1"
    assert row["entity_links_json"] == "[]"
    assert json.loads(row["text_analysis_json"])["neg_prob"] == 0.85


def test_scored_values_uses_per_brand_crs_and_top_level_probabilities():
    analyzer = PostAnalyzer(
        classifier=FakeClassifier(),
        use_linking=False,
        default_brand_id="vinfast",
    )
    scored = analyzer.analyze(payload())
    row = scored.flat_row()
    link = {"brand_id": "vinfast", "role": "primary", "link_confidence": 0.9}
    analysis = json.loads(row["text_analysis_json"])

    values = _scored_values(row, link, analysis)

    assert len(values) == 24
    assert _SCORED_TEMPLATE.count("%s") == 24
    assert values[0] == "news-1"
    assert values[1] == "vinfast"
    assert values[8] == pytest.approx(0.9)
    assert values[9] == pytest.approx(0.85)
    assert values[10] == pytest.approx(0.70)
    assert values[11] == pytest.approx(0.55)
    assert values[12] == "negative"
    assert values[15] == pytest.approx(1.0)
    assert values[19] == pytest.approx(analysis["brands"]["vinfast"]["crs"])
    assert values[19] >= 70.0
    assert json.loads(values[20])["negative"] == pytest.approx(0.85)
    assert values[23] == "test/fake"


def test_analyze_many_classifies_in_one_batch_and_isolates_bad_posts():
    classifier = FakeClassifier()
    analyzer = PostAnalyzer(
        classifier=classifier,
        use_linking=False,
        default_brand_id="vinfast",
    )

    results = analyzer.analyze_many(
        [payload(), payload(post_id=""), payload(post_id="news-2")]
    )

    assert classifier.batch_sizes == [2]
    assert [item is not None for item in results] == [True, False, True]
    assert results[2].linked["post_id"] == "news-2"


def test_analyze_many_marks_near_duplicate_campaign_posts():
    classifier = FakeClassifier()
    analyzer = PostAnalyzer(
        classifier=classifier,
        use_linking=False,
        default_brand_id="vinfast",
        use_dedup=True,
    )
    clone_text = "Xe điện VinFast gặp lỗi pin nghiêm trọng tại Hà Nội cần kiểm tra gấp"
    results = analyzer.analyze_many(
        [
            payload(post_id="p1", created_at="2026-12-01T00:00:00Z", text=clone_text),
            payload(post_id="p2", created_at="2026-12-01T00:01:00Z", text=clone_text + "!!!"),
        ]
    )
    assert results[0] is not None and results[1] is not None
    assert results[0].is_duplicate is False
    assert results[1].is_duplicate is True
    assert results[0].cluster_id is not None
    assert results[1].cluster_id == results[0].cluster_id
    assert results[1].brand_crs["vinfast"].crs < results[0].brand_crs["vinfast"].crs
