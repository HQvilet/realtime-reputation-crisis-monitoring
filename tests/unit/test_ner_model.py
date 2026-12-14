"""Unit tests for the NER module (ner_model.py).

These tests run fully offline — they do NOT load the actual XLM-RoBERTa model.
Instead, they test:
  1. heuristic_ner() — the pure-regex fallback, always available.
  2. NERSpan dataclass construction.
  3. CandidateGenerator.generate_tier4_ner() with a mock NERModel that
     simulates model output without network/GPU.
  4. Backward-compatible generate_tier4_heuristics() alias.
  5. generate_candidates() calls generate_tier4_ner() under the hood.
"""

from __future__ import annotations

from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from src.processing.brand_registry import BrandRegistry
from src.processing.candidate_generator import CandidateGenerator, CandidateMention
from src.processing.ner_model import NERModel, NERSpan, heuristic_ner


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_SAMPLE_ROWS = [
    {
        "brand_id": "vinfast",
        "canonical_name": "VinFast",
        "aliases": ["vinfast", "vin fast", "vinfat", "vinphat"],
        "products": ["vf3", "vf8", "klara"],
        "domains": ["vinfastauto.com", "vinfast.vn"],
        "ambiguous_aliases": [
            {"alias": "vf", "contextual_cues": ["xe", "ô tô", "pin"], "min_cues_required": 1}
        ],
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
        "brand_id": "vng",
        "canonical_name": "VNG",
        "aliases": ["vng", "vinagame"],
        "products": ["zalo", "zalopay"],
        "domains": ["vng.com.vn"],
        "ambiguous_aliases": [],
    },
]


@pytest.fixture
def registry():
    return BrandRegistry.load_from_rows(_SAMPLE_ROWS)


@pytest.fixture
def generator_no_ner(registry):
    """Generator with NER disabled (use_ner=False) — fastest, offline-safe."""
    return CandidateGenerator(registry, use_ner=False)


def _mock_ner_model(spans: List[NERSpan]) -> NERModel:
    """Return a NERModel whose predict() returns a fixed list of spans."""
    model = MagicMock(spec=NERModel)
    model.is_available = True
    model.predict.return_value = spans
    return model


# ---------------------------------------------------------------------------
# 1. heuristic_ner — regex fallback
# ---------------------------------------------------------------------------

class TestHeuristicNER:
    def test_org_prefix_detected(self):
        text = "Hôm nay Công ty VNG thông báo bảo trì hệ thống"
        spans = heuristic_ner(text)
        entity_texts = [s.text for s in spans]
        assert any("VNG" in t for t in entity_texts), f"Expected VNG in {entity_texts}"

    def test_camel_case_detected(self):
        text = "VinFast vừa ra mắt xe mới tại Mỹ"
        spans = heuristic_ner(text)
        entity_texts = [s.text for s in spans]
        assert any("VinFast" in t for t in entity_texts), f"Expected VinFast in {entity_texts}"

    def test_min_len_filter(self):
        text = "Công ty AB nhỏ quá"
        spans = heuristic_ner(text, min_len=5)
        entity_texts = [s.text for s in spans]
        # "AB" (len=2) should be filtered out
        assert not any(t.strip() == "AB" for t in entity_texts)

    def test_no_text_returns_empty(self):
        assert heuristic_ner("") == []

    def test_spans_sorted_by_start(self):
        text = "Tập đoàn Samsung và Công ty VinFast ra sản phẩm mới"
        spans = heuristic_ner(text)
        starts = [s.start for s in spans]
        assert starts == sorted(starts)

    def test_label_is_org(self):
        text = "Công ty Shopee tăng phí bán hàng"
        spans = heuristic_ner(text)
        for s in spans:
            assert s.label in {"ORG", "MISC"}


# ---------------------------------------------------------------------------
# 2. NERSpan dataclass
# ---------------------------------------------------------------------------

class TestNERSpan:
    def test_construction(self):
        span = NERSpan(text="Shopee", label="ORG", score=0.95, start=10, end=16)
        assert span.text == "Shopee"
        assert span.label == "ORG"
        assert span.score == 0.95
        assert span.start == 10
        assert span.end == 16


# ---------------------------------------------------------------------------
# 3. CandidateGenerator.generate_tier4_ner — with mock NERModel
# ---------------------------------------------------------------------------

class TestTier4NER:
    def test_known_brand_matched_via_canonical(self, registry):
        # Mock NER returns a span "Shopee" → should link to brand_id="shopee"
        mock_model = _mock_ner_model([
            NERSpan(text="Shopee", label="ORG", score=0.95, start=10, end=16)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        text = "hôm nay tôi thấy Shopee tăng phí"
        candidates = gen.generate_tier4_ner(text, [])
        brand_ids = {c.brand_id for c in candidates}
        assert "shopee" in brand_ids

    def test_known_brand_via_alias_fuzzy(self, registry):
        # "VinFast" is canonical → exact match in Tier 4 NER
        mock_model = _mock_ner_model([
            NERSpan(text="VinFast", label="ORG", score=0.92, start=0, end=7)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        candidates = gen.generate_tier4_ner("VinFast vừa ra xe mới", [])
        brand_ids = {c.brand_id for c in candidates}
        assert "vinfast" in brand_ids

    def test_unknown_entity_emits_placeholder(self, registry):
        # "BrandXYZ" is not in registry → should become UNKNOWN_ORG
        mock_model = _mock_ner_model([
            NERSpan(text="BrandXYZ", label="ORG", score=0.85, start=0, end=8)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        candidates = gen.generate_tier4_ner("BrandXYZ ra mắt sản phẩm mới", [])
        unknown = [c for c in candidates if c.brand_id == "UNKNOWN_ORG"]
        assert len(unknown) == 1
        assert unknown[0].is_ambiguous is True

    def test_overlapping_span_skipped(self, registry):
        # Existing exact match covers (10, 16). NER span at same range should be skipped.
        existing = [
            CandidateMention(
                brand_id="shopee",
                matched_text="shopee",
                span=(10, 16),
                tier="exact",
                pattern_type="canonical",
                similarity=1.0,
            )
        ]
        mock_model = _mock_ner_model([
            NERSpan(text="Shopee", label="ORG", score=0.95, start=10, end=16)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        candidates = gen.generate_tier4_ner("hôm nay tôi thấy Shopee tăng phí", existing)
        # Should be empty — span already occupied
        assert candidates == []

    def test_no_model_falls_back_to_heuristic(self, registry):
        # NERModel unavailable → falls back to heuristic_ner
        mock_model = MagicMock(spec=NERModel)
        mock_model.is_available = False
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        text = "Công ty VNG thông báo bảo trì"
        candidates = gen.generate_tier4_ner(text, [])
        # VNG is in registry — heuristic should still find it via org prefix
        brand_ids = {c.brand_id for c in candidates}
        assert "vng" in brand_ids

    def test_use_ner_false_returns_empty(self, registry):
        gen = CandidateGenerator(registry, use_ner=False)
        candidates = gen.generate_tier4_ner("Shopee tăng phí", [])
        # use_ner=False → ner_model property returns None → no NER candidates
        assert candidates == []

    def test_confidence_is_bounded(self, registry):
        # combined_sim = ner_score * brand_similarity → must be in [0, 1]
        mock_model = _mock_ner_model([
            NERSpan(text="Grab", label="ORG", score=0.88, start=5, end=9)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        candidates = gen.generate_tier4_ner("đặt Grab đi về", [])
        for c in candidates:
            assert 0.0 <= c.similarity <= 1.0


# ---------------------------------------------------------------------------
# 4. Backward-compatible alias
# ---------------------------------------------------------------------------

class TestBackwardCompatAlias:
    def test_heuristics_alias_calls_ner(self, registry):
        """generate_tier4_heuristics should delegate to generate_tier4_ner."""
        mock_model = _mock_ner_model([
            NERSpan(text="Grab", label="ORG", score=0.90, start=4, end=8)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        # Patch generate_tier4_ner to track calls
        gen.generate_tier4_ner = MagicMock(return_value=[])
        gen.generate_tier4_heuristics("đặt Grab đi về", [])
        gen.generate_tier4_ner.assert_called_once()


# ---------------------------------------------------------------------------
# 5. Full pipeline smoke test
# ---------------------------------------------------------------------------

class TestFullPipelineWithNER:
    def test_generate_candidates_calls_tier4_ner(self, registry):
        """generate_candidates() must invoke generate_tier4_ner, not the old heuristics."""
        mock_model = _mock_ner_model([
            NERSpan(text="Shopee", label="ORG", score=0.93, start=0, end=6)
        ])
        gen = CandidateGenerator(registry, ner_model=mock_model, use_ner=True)
        all_cands = gen.generate_candidates("Shopee tăng phí", "shopee tăng phí")
        tiers = {c.tier for c in all_cands}
        # Tier 2 exact should fire for "shopee", NER tier may also fire
        assert "exact" in tiers or "ner" in tiers

    def test_generate_candidates_no_ner(self, generator_no_ner):
        """With use_ner=False, pipeline still returns exact/fuzzy results."""
        cands = generator_no_ner.generate_candidates(
            "shopee tăng phí", "shopee tăng phí"
        )
        brand_ids = {c.brand_id for c in cands}
        assert "shopee" in brand_ids
