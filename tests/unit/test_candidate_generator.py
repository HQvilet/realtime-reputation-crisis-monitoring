"""Unit tests for Candidate Generation."""

import pytest

from src.processing.brand_registry import BrandRegistry
from src.processing.candidate_generator import CandidateGenerator

_SAMPLE_ROWS = [
    {
        "brand_id": "vinfast",
        "canonical_name": "VinFast",
        "aliases": ["vinfast", "vin fast"],
        "products": ["vf3", "vf8", "klara"],
        "domains": ["vinfastauto.com", "vinfast.vn"],
        "ambiguous_aliases": [{"alias": "vf", "contextual_cues": ["xe", "ô tô", "pin"], "min_cues_required": 1}],
    },
    {
        "brand_id": "shopee",
        "canonical_name": "Shopee",
        "aliases": ["shopee", "shoppee"],
        "products": ["shopeepay", "shopeefood"],
        "domains": ["shopee.vn"],
        "ambiguous_aliases": [],
    },
    {
        "brand_id": "grab",
        "canonical_name": "Grab",
        "aliases": ["grab"],
        "products": ["grabfood", "grabcar"],
        "domains": ["grab.com"],
        "ambiguous_aliases": [],
    },
    {
        "brand_id": "be",
        "canonical_name": "Be",
        "aliases": ["be"],
        "products": ["be car", "becar", "bebike"],
        "domains": ["be.com.vn"],
        "ambiguous_aliases": [],
    },
    {
        "brand_id": "vng",
        "canonical_name": "VNG",
        "aliases": ["vng", "công ty vng"],
        "products": ["zalo", "zalopay"],
        "domains": ["vng.com.vn"],
        "ambiguous_aliases": [],
    },
]


@pytest.fixture
def generator():
    registry = BrandRegistry.load_from_rows(_SAMPLE_ROWS)
    return CandidateGenerator(registry)


def test_url_metadata_does_not_trigger_linking():
    registry = BrandRegistry.load_from_rows(_SAMPLE_ROWS)
    gen = CandidateGenerator(registry, use_ner=False)
    post = {
        "url": "https://shopee.vn/product/123",
    }
    text = "Travelling to HCM w/ a school group"
    cands = gen.generate_candidates(text, text.lower(), post)
    assert cands == []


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


def test_heuristic_matching(generator):
    display_text = "Thông tin từ Công ty VNG về việc bảo trì hệ thống"
    lower_text = display_text.lower()
    cands_exact = generator.generate_tier2_exact(lower_text)
    cands_heur = generator.generate_tier4_heuristics(display_text, cands_exact)
    brands = {c.brand_id for c in cands_exact + cands_heur}
    assert "vng" in brands
