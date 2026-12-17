"""Unit tests for Entity Disambiguation."""

from pathlib import Path
import pytest
from src.models.entity_disambiguation import (
    EntityDisambiguator,
    LinkingStatus,
)
from src.processing.brand_registry import BrandRegistry
from src.processing.candidate_generator import CandidateGenerator


@pytest.fixture
def disambiguator():
    registry = BrandRegistry.load_from_rows(
        [
            {
                "brand_id": "vinfast",
                "canonical_name": "VinFast",
                "aliases": ["vinfast", "vin fast"],
                "products": ["vf8"],
                "domains": ["vinfastauto.com"],
                "ambiguous_aliases": [
                    {
                        "alias": "vf",
                        "contextual_cues": ["xe", "ô tô", "pin", "trạm sạc", "ev"],
                        "min_cues_required": 1,
                    }
                ],
            },
            {
                "brand_id": "grab",
                "canonical_name": "Grab",
                "aliases": ["grab"],
                "products": ["grabfood", "grabcar"],
                "domains": ["grab.com"],
                "ambiguous_aliases": [],
            },
        ]
    )
    cand_gen = CandidateGenerator(registry, use_ner=False)
    disam = EntityDisambiguator(registry)
    return cand_gen, disam


def test_ambiguous_alias_without_cues_discarded(disambiguator):
    cand_gen, disam = disambiguator
    # "vf" without auto/EV context cues
    text = "Hôm nay tôi xem chương trình trên kênh truyền hình vf rất hay"
    cands = cand_gen.generate_candidates(text, text.lower())
    results = disam.disambiguate(cands, text.lower())

    vf_results = [r for r in results if r.brand_id == "vinfast"]
    assert len(vf_results) > 0
    # Should be discarded due to lack of automotive/EV cues
    assert vf_results[0].status == LinkingStatus.DISCARDED
    assert vf_results[0].link_confidence < 0.50


def test_ambiguous_alias_with_cues_autolinked(disambiguator):
    cand_gen, disam = disambiguator
    # "vf" WITH automotive / battery cues
    text = "Chiếc xe điện vf của tôi vừa bị lỗi pin tại trạm sạc"
    cands = cand_gen.generate_candidates(text, text.lower())
    results = disam.disambiguate(cands, text.lower())

    vf_results = [r for r in results if r.brand_id == "vinfast"]
    assert len(vf_results) > 0
    assert vf_results[0].status == LinkingStatus.AUTO_LINKED
    assert vf_results[0].link_confidence >= 0.80
    assert len(vf_results[0].contextual_cues_found) >= 1


def test_canonical_brand_high_confidence(disambiguator):
    cand_gen, disam = disambiguator
    text = "Người dùng phản ánh dịch vụ GrabFood giao hàng trễ"
    cands = cand_gen.generate_candidates(text, text.lower())
    results = disam.disambiguate(cands, text.lower())

    grab_results = [r for r in results if r.brand_id == "grab"]
    assert len(grab_results) > 0
    assert grab_results[0].status == LinkingStatus.AUTO_LINKED
    assert grab_results[0].link_confidence >= 0.90
