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

    assert len(values) == 25
    assert _SCORED_TEMPLATE.count("%s") == 25
    assert values[0] == "news-1"
    assert values[1] == "vinfast"
    assert values[8] == pytest.approx(0.9)
    assert values[9] == pytest.approx(0.85)
    assert values[10] == pytest.approx(0.70)
    assert values[11] == pytest.approx(0.55)
    assert values[12] == "negative"
    assert len(json.loads(values[13])) > 0  # topics populated
    assert len(json.loads(values[14])) > 0  # aspects populated
    assert values[16] == pytest.approx(1.0)
    assert values[20] == pytest.approx(analysis["brands"]["vinfast"]["crs"])
    assert values[20] >= 70.0
    assert json.loads(values[21])["negative"] == pytest.approx(0.85)
    assert values[24] == "test/fake"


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


class TargetAwareClassifier:
    """Returns different sentiment based on the isolated entity clause (no [E] tags)."""

    model_version = "test/target-aware"

    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def classify(self, texts, *, batch_size: int = 16):
        self.seen_texts.extend(texts)
        return [self.classify_one(t) for t in texts]

    def classify_one(self, text: str) -> ClassificationResult:
        is_vinfast_clause = "VinFast" in text and "Grab" not in text
        if is_vinfast_clause:
            return ClassificationResult(
                sentiment_label="negative",
                sentiment_probs={"negative": 0.90, "neutral": 0.05, "positive": 0.05},
                neg_prob=0.90,
                emotion_probs={"anger": 0.80, "disgust": 0.40},
                crisis_probs={"product_safety": 0.88, "other": 0.10},
                spam_prob=0.02,
                top_emotion="anger",
                top_crisis="product_safety",
                model_version=self.model_version,
            )
        return ClassificationResult(
            sentiment_label="positive",
            sentiment_probs={"negative": 0.05, "neutral": 0.15, "positive": 0.80},
            neg_prob=0.05,
            emotion_probs={"anger": 0.01, "disgust": 0.01},
            crisis_probs={"product_safety": 0.02, "other": 0.10},
            spam_prob=0.01,
            top_emotion="joy",
            top_crisis="other",
            model_version=self.model_version,
        )


def test_analyze_many_scores_multi_brand_targets_independently():
    from types import SimpleNamespace

    class MultiBrandLinker:
        def link_entities(self, post):
            text = post["text"]
            return SimpleNamespace(
                normalized_text=text.lower(),
                entities=[],
                target_records=[
                    SimpleNamespace(
                        brand_id="vinfast",
                        canonical_name="VinFast",
                        role="primary",
                        target_text=text.replace("VinFast", "[E] VinFast [/E]"),
                        link_confidence=0.98,
                        is_multi_brand=True,
                        all_mentioned_brands=["vinfast", "grab"],
                    ),
                    SimpleNamespace(
                        brand_id="grab",
                        canonical_name="Grab",
                        role="competitor",
                        target_text=text.replace("Grab", "[E] Grab [/E]"),
                        link_confidence=0.95,
                        is_multi_brand=True,
                        all_mentioned_brands=["vinfast", "grab"],
                    ),
                ],
            )

    classifier = TargetAwareClassifier()
    analyzer = PostAnalyzer(
        linker=MultiBrandLinker(),
        classifier=classifier,
        use_linking=True,
        use_dedup=False,
    )
    post = payload(
        text="VinFast thu hồi xe do lỗi pin, trong khi Grab giao hàng rất tốt."
    )
    results = analyzer.analyze_many([post])
    scored = results[0]
    assert scored is not None
    assert len(classifier.seen_texts) == 2
    # Untrained [E] markers are stripped before ONNX; each brand gets its own clause
    assert all("[E]" not in t and "[/E]" not in t for t in classifier.seen_texts)
    assert any("VinFast" in t and "Grab" not in t for t in classifier.seen_texts)
    assert any("Grab" in t and "VinFast" not in t for t in classifier.seen_texts)

    analysis = scored.analysis()
    vf = analysis["brands"]["vinfast"]
    gr = analysis["brands"]["grab"]
    assert vf["sentiment_label"] == "negative"
    assert gr["sentiment_label"] == "positive"
    assert vf["crs"] >= 70.0
    assert gr["crs"] <= 20.0
    # Aspects are scoped per brand without cross-brand leakage
    vf_aspect_names = {a["aspect"] for a in vf["aspects"]}
    gr_aspect_names = {a["aspect"] for a in gr["aspects"]}
    assert "product_safety" in vf_aspect_names and "delivery_operations" not in vf_aspect_names
    assert "delivery_operations" in gr_aspect_names and "product_safety" not in gr_aspect_names

    # Verify _scored_values persists distinct per-brand sentiment/CRS into posts_scored
    row = scored.flat_row()
    links = json.loads(row["entity_links_json"])
    vf_vals = _scored_values(row, links[0], analysis)
    gr_vals = _scored_values(row, links[1], analysis)
    assert vf_vals[12] == "negative"
    assert gr_vals[12] == "positive"
    assert vf_vals[20] >= 70.0
    assert gr_vals[20] <= 20.0
