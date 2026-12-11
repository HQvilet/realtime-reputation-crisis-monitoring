"""Unit tests for Candidate Generation."""

from pathlib import Path
import pytest
from src.processing.brand_registry import BrandRegistry
from src.processing.candidate_generator import CandidateGenerator


@pytest.fixture
def generator():
    registry = BrandRegistry.load_from_json(Path("configs/brand_registry.json"))
    return CandidateGenerator(registry)


def test_metadata_extraction(generator):
    post = {
        "url": "https://shopee.vn/product/123",
        "brand_query": '"VinFast" OR "Grab" sự cố',
    }
    cands = generator.generate_tier1_metadata(post)
    brands = {c.brand_id for c in cands}
    assert "shopee" in brands
    assert "vinfast" in brands
    assert "grab" in brands


def test_exact_matching_with_boundary(generator):
    # 'be' should NOT match in words like 'maybe' or 'number'
    text = "maybe there is a number here"
    cands = generator.generate_tier2_exact(text)
    be_cands = [c for c in cands if c.brand_id == "be"]
    assert len(be_cands) == 0

    # 'be' should match as a separate word
    text2 = "hôm nay tôi đi be car rất nhanh"
    cands2 = generator.generate_tier2_exact(text2)
    be_cands2 = [c for c in cands2 if c.brand_id == "be"]
    assert len(be_cands2) > 0


def test_fuzzy_matching_typos(generator):
    # 'shopeee' is a typo not explicitly listed in exact dictionary
    text = "sàn shopeee làm ăn lừa đảo khách hàng"
    cands_exact = generator.generate_tier2_exact(text)
    cands_fuzzy = generator.generate_tier3_fuzzy(text, cands_exact)

    matched_brands = {c.brand_id for c in cands_fuzzy}
    assert "shopee" in matched_brands
    assert any(c.matched_text == "shopeee" for c in cands_fuzzy)


def test_heuristic_matching(generator):
    display_text = "Thông tin từ Công ty VNG về việc bảo trì hệ thống"
    lower_text = display_text.lower()
    cands_exact = generator.generate_tier2_exact(lower_text)
    cands_heur = generator.generate_tier4_heuristics(display_text, cands_exact)
    brands = {c.brand_id for c in cands_exact + cands_heur}
    assert "vng" in brands
