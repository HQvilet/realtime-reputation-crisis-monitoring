"""Unit tests for Target-dependent Sentiment preparation."""

from pathlib import Path
import pytest
from src.models.entity_disambiguation import DisambiguatedEntity, LinkingStatus
from src.models.target_sentiment import TargetSentimentFormatter


def test_single_brand_record():
    formatter = TargetSentimentFormatter()
    post = {"text": "Dịch vụ Shopee giao hàng rất tốt", "brand_query": "Shopee"}
    entities = [
        DisambiguatedEntity(
            brand_id="shopee",
            canonical_name="Shopee",
            matched_mention="Shopee",
            span=(8, 14),
            link_confidence=0.95,
            status=LinkingStatus.AUTO_LINKED,
            match_tier="exact",
            pattern_type="canonical",
        )
    ]

    records = formatter.prepare_records(post, entities)
    assert len(records) == 1
    assert records[0].brand_id == "shopee"
    assert records[0].role == "primary"
    assert records[0].is_multi_brand is False
    assert "[E] Shopee [/E]" in records[0].target_text


def test_multi_brand_target_separation():
    formatter = TargetSentimentFormatter()
    raw_text = "Shopee hỗ trợ tốt hơn Lazada nhiều"
    post = {"text": raw_text, "brand_query": "Shopee"}

    entities = [
        DisambiguatedEntity(
            brand_id="shopee",
            canonical_name="Shopee",
            matched_mention="Shopee",
            span=(0, 6),
            link_confidence=0.95,
            status=LinkingStatus.AUTO_LINKED,
            match_tier="exact",
            pattern_type="canonical",
        ),
        DisambiguatedEntity(
            brand_id="lazada",
            canonical_name="Lazada",
            matched_mention="Lazada",
            span=(22, 28),
            link_confidence=0.95,
            status=LinkingStatus.AUTO_LINKED,
            match_tier="exact",
            pattern_type="canonical",
        ),
    ]

    records = formatter.prepare_records(post, entities)
    # MUST yield 2 records (1 per brand)
    assert len(records) == 2

    shopee_rec = next(r for r in records if r.brand_id == "shopee")
    lazada_rec = next(r for r in records if r.brand_id == "lazada")

    assert shopee_rec.role == "primary"  # supported by brand_query
    assert lazada_rec.role == "competitor"

    assert "[E] Shopee [/E]" in shopee_rec.target_text
    assert "[E] Lazada [/E]" in lazada_rec.target_text
    assert shopee_rec.is_multi_brand is True


def test_format_target_text_reanchors_shifted_span_after_normalization():
    formatter = TargetSentimentFormatter()
    # Suppose upstream Tier 2 computed span=(0, 7) on normalized text after stripping URL,
    # whereas in the original text "VinFast" starts much later.
    raw_text = "https://example.com/news/12345 VinFast thu hồi xe điện"
    entities = [
        DisambiguatedEntity(
            brand_id="vinfast",
            canonical_name="VinFast",
            matched_mention="vinfast",
            span=(0, 7),  # shifted offset from normalized text
            link_confidence=0.98,
            status=LinkingStatus.AUTO_LINKED,
            match_tier="exact",
            pattern_type="canonical",
        )
    ]

    marked = formatter.format_target_text(raw_text, "vinfast", entities)
    assert "[E] VinFast [/E]" in marked
    assert "[E] https:/ [/E]" not in marked


def test_extract_entity_context_strips_markers_and_scopes_multi_brand_clauses():
    target_vf = "[E] VinFast [/E] thu hồi xe do lỗi pin, trong khi Grab giao hàng rất tốt."
    target_grab = "VinFast thu hồi xe do lỗi pin, trong khi [E] Grab [/E] giao hàng rất tốt."

    single_ctx = TargetSentimentFormatter.extract_entity_context(target_vf, is_multi_brand=False)
    assert "[E]" not in single_ctx and "[/E]" not in single_ctx
    assert "VinFast" in single_ctx and "Grab" in single_ctx

    vf_ctx = TargetSentimentFormatter.extract_entity_context(target_vf, is_multi_brand=True)
    grab_ctx = TargetSentimentFormatter.extract_entity_context(target_grab, is_multi_brand=True)

    assert "[E]" not in vf_ctx and "[E]" not in grab_ctx
    assert "VinFast" in vf_ctx and "lỗi pin" in vf_ctx and "Grab" not in vf_ctx
    assert "Grab" in grab_ctx and "giao hàng" in grab_ctx and "VinFast" not in grab_ctx
