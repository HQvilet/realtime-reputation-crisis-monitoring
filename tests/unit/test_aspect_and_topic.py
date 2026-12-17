"""Unit tests for entity-aware AspectExtractor and streaming TopicExtractor."""

from __future__ import annotations

from types import SimpleNamespace

from src.processing.aspect_extractor import AspectExtractor
from src.processing.topic_extractor import TopicExtractor


def test_aspect_extractor_extracts_vietnamese_aspects_and_opinion_spans():
    extractor = AspectExtractor()
    text = "VinFast thu hồi xe điện do lỗi pin nghiêm trọng, dịch vụ bảo hành phản hồi chậm."
    aspects = extractor.extract(text, default_sentiment="negative")

    by_name = {item.aspect: item for item in aspects}
    assert "product_safety" in by_name
    assert "battery_hardware" in by_name
    assert "customer_service" in by_name

    assert by_name["battery_hardware"].sentiment == "negative"
    assert by_name["battery_hardware"].opinion_span is not None
    assert by_name["product_safety"].sentiment == "negative"
    assert by_name["customer_service"].sentiment == "negative"


def test_aspect_extractor_handles_negation_reversing_positive_opinion():
    extractor = AspectExtractor()
    text = "Chất lượng sản phẩm không tốt như quảng cáo, giá cả quá đắt."
    aspects = extractor.extract(text, default_sentiment="neutral")

    by_name = {item.aspect: item for item in aspects}
    assert "product_quality" in by_name
    assert by_name["product_quality"].sentiment == "negative"
    assert "không" in (by_name["product_quality"].opinion_span or "").lower()
    assert "pricing_fees" in by_name
    assert by_name["pricing_fees"].sentiment == "negative"


def test_aspect_extractor_boosts_aspects_near_target_entity():
    extractor = AspectExtractor()
    raw = (
        "VinFast gặp sự cố lỗi pin nghiêm trọng. "
        + ("Nội dung phân tích thị trường xe điện trong khu vực Đông Nam Á rất dài. " * 4)
        + "Shopee bị phàn nàn về giao hàng chậm."
    )
    vf_target = raw.replace("VinFast", "[E] VinFast [/E]")
    vf_aspects = {
        a.aspect: a
        for a in extractor.extract(raw, target_text=vf_target, default_sentiment="negative")
    }
    assert vf_aspects["battery_hardware"].confidence > vf_aspects["delivery_operations"].confidence


def test_topic_extractor_combines_hashtags_crises_aspects_and_keyphrases():
    extractor = TopicExtractor(max_topics=8)
    texts = [
        "VinFast thu hồi xe điện lỗi pin tại Hà Nội #VinFast #ThuHoiXe",
        "Shopee tăng phí sàn khiến nhiều nhà bán hàng bức xúc #Shopee",
    ]
    crises = [
        [SimpleNamespace(crisis_type="product_safety", probability=0.92)],
        [SimpleNamespace(crisis_type="pricing", probability=0.81)],
    ]
    aspects = [
        [SimpleNamespace(aspect="battery_hardware", confidence=0.90)],
        [SimpleNamespace(aspect="pricing_fees", confidence=0.88)],
    ]

    batch = extractor.extract_batch(
        texts, activated_crises_list=crises, aspects_list=aspects
    )
    assert len(batch) == 2

    vf_topics = {item.topic: item.source for item in batch[0]}
    assert "#vinfast" in vf_topics and vf_topics["#vinfast"] == "hashtag"
    assert "product_safety" in vf_topics and vf_topics["product_safety"] == "crisis_taxonomy"
    assert "battery_hardware" in vf_topics and vf_topics["battery_hardware"] == "aspect"
    assert any(item.source == "keyphrase" for item in batch[0])

    sp_topics = {item.topic: item.source for item in batch[1]}
    assert "#shopee" in sp_topics
    assert "pricing" in sp_topics
    assert "pricing_fees" in sp_topics
