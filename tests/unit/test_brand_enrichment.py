"""Offline unit tests for NER + LLM automatic brand discovery & enrichment."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config.settings import Settings
from src.enrichment.llm_client import LLMBrandEnricher, LLMClientError, parse_llm_json
from src.enrichment.pipeline import (
    AutoBrandDiscoveryPipeline,
    find_existing_brand_collision,
    sanitize_brand_payload,
)
from src.processing.brand_registry import BrandEntity, BrandRegistry
from src.processing.candidate_generator import CandidateMention
from src.processing.entity_linker import MultilingualEntityLinker


# ---------------------------------------------------------------------------
# 1. LLM JSON parsing & provider envelopes (offline)
# ---------------------------------------------------------------------------


def test_parse_llm_json_handles_plain_and_fenced_json():
    raw_plain = '{"is_brand": true, "confidence": 0.92, "canonical_name": "Giao Hàng Nhanh"}'
    assert parse_llm_json(raw_plain)["canonical_name"] == "Giao Hàng Nhanh"

    raw_fenced = 'Here is the result:\n```json\n{"is_brand": false, "confidence": 0.88, "reason": "generic"}\n```'
    parsed = parse_llm_json(raw_fenced)
    assert parsed["is_brand"] is False
    assert parsed["reason"] == "generic"

    with pytest.raises(LLMClientError):
        parse_llm_json("not json at all")


def test_llm_client_gemini_and_openai_envelopes(monkeypatch):
    gemini_enricher = LLMBrandEnricher(
        provider="gemini",
        api_key="fake-key",
        model="gemini-3.5-flash-lite",
    )
    fake_gemini_envelope = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "is_brand": True,
                                    "confidence": 0.94,
                                    "reason": "Vietnamese logistics brand",
                                    "brand_id": "ghn",
                                    "canonical_name": "Giao Hàng Nhanh",
                                    "aliases": ["ghn", "giao hang nhanh"],
                                    "products": ["GHN Express"],
                                    "domains": ["ghn.vn"],
                                    "ambiguous_aliases": [],
                                    "target_languages": ["vi"],
                                    "description": "Logistics company in Vietnam.",
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    monkeypatch.setattr(
        gemini_enricher,
        "_http_post_json",
        lambda url, payload, headers: fake_gemini_envelope,
    )
    res_gemini = gemini_enricher.enrich_brand("Giao Hàng Nhanh", ["Đơn hàng GHN bị trễ"])
    assert res_gemini["is_brand"] is True
    assert res_gemini["llm_model"] == "gemini-3.5-flash-lite"
    assert res_gemini["canonical_name"] == "Giao Hàng Nhanh"

    openai_enricher = LLMBrandEnricher(
        provider="openai",
        api_key="fake-key",
        model="gpt-4o-mini",
    )
    fake_openai_envelope = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "is_brand": False,
                            "confidence": 0.91,
                            "reason": "Government ministry",
                        }
                    )
                }
            }
        ]
    }
    monkeypatch.setattr(
        openai_enricher,
        "_http_post_json",
        lambda url, payload, headers: fake_openai_envelope,
    )
    res_openai = openai_enricher.enrich_brand("Bộ Công Thương", ["Bộ Công Thương ra thông báo"])
    assert res_openai["is_brand"] is False
    assert res_openai["llm_model"] == "gpt-4o-mini"


# ---------------------------------------------------------------------------
# 2. Payload sanitization & collision filtering
# ---------------------------------------------------------------------------


def test_sanitize_brand_payload_slug_short_alias_and_collision():
    existing = BrandRegistry(
        [
            BrandEntity(
                brand_id="vinfast",
                canonical_name="VinFast",
                aliases=["vinfast", "xe điện vinfast"],
                products=["vf3", "vf8"],
                domains=["vinfastauto.com"],
            )
        ]
    )
    raw = {
        "brand_id": "Giao Hàng Nhanh!",
        "canonical_name": "Giao Hàng Nhanh",
        "aliases": [
            "GHN",  # <= 3 chars -> must be demoted to ambiguous_aliases
            "giao hàng nhanh",
            "vinfast",  # collides with existing registry -> must be stripped
            "giao hàng nhanh",  # duplicate -> deduplicated
        ],
        "products": ["GHN Express", "vf8"],  # vf8 collides -> stripped
        "domains": ["https://www.ghn.vn/", "vinfastauto.com"],  # vinfastauto.com collides
        "ambiguous_aliases": [],
        "target_languages": ["vi", "en"],
        "description": "Dịch vụ giao hàng tại Việt Nam.",
    }
    sanitized = sanitize_brand_payload(raw, existing_registry=existing)
    assert sanitized["brand_id"] == "giao_hang_nhanh"
    assert "ghn" not in sanitized["aliases"]
    assert "vinfast" not in sanitized["aliases"]
    assert "giao hang nhanh" in sanitized["aliases"]
    assert sanitized["products"] == ["ghn express"]
    assert sanitized["domains"] == ["ghn.vn"]

    amb_map = {a["alias"]: a for a in sanitized["ambiguous_aliases"]}
    assert "ghn" in amb_map
    assert "ghn express" in amb_map["ghn"]["contextual_cues"]

    # Collision check against existing brand
    assert find_existing_brand_collision({"canonical_name": "VinFast"}, existing) == "vinfast"
    assert find_existing_brand_collision(sanitized, existing) is None


# ---------------------------------------------------------------------------
# 3. Pipeline run_once: auto_registered, enriched, and rejected branches
# ---------------------------------------------------------------------------


class _FakeCandidateRepo:
    def __init__(self, pending: List[Dict[str, Any]]):
        self.pending = pending
        self.saved: Dict[str, Dict[str, Any]] = {}

    def list_pending_enrichment(self, *, min_mentions: int, min_posts: int, limit: int):
        return self.pending[:limit]

    def save_enrichment_result(self, **kwargs):
        self.saved[kwargs["normalized_name"]] = kwargs


class _FakeRegistryRepo:
    def __init__(self, initial: Optional[List[Dict[str, Any]]] = None):
        self.brands: Dict[str, Dict[str, Any]] = {
            b["brand_id"]: b for b in (initial or [])
        }

    def list_active_brands(self):
        return list(self.brands.values())

    def upsert_brand(self, brand_dict: Dict[str, Any], commit: bool = True):
        self.brands[brand_dict["brand_id"]] = dict(brand_dict)


class _FakeLLM:
    model = "gemini-3.5-flash-lite"

    def __init__(self, responses: Dict[str, Dict[str, Any]]):
        self._responses = responses

    def enrich_brand(self, candidate_name: str, sample_contexts: List[str]):
        resp = dict(self._responses[candidate_name])
        resp.setdefault("llm_model", self.model)
        return resp


def test_pipeline_run_once_all_three_branches():
    pending = [
        {
            "normalized_name": "giao hàng nhanh",
            "display_name": "Giao Hàng Nhanh",
            "sample_contexts": ["Giao Hàng Nhanh làm mất kiện hàng"],
        },
        {
            "normalized_name": "quán trà sữa xyz",
            "display_name": "Quán Trà Sữa XYZ",
            "sample_contexts": ["Quán Trà Sữa XYZ ở quận 1"],
        },
        {
            "normalized_name": "bộ công thương",
            "display_name": "Bộ Công Thương",
            "sample_contexts": ["Bộ Công Thương kiểm tra thị trường"],
        },
    ]
    llm = _FakeLLM(
        {
            "Giao Hàng Nhanh": {
                "is_brand": True,
                "confidence": 0.95,
                "reason": "Major logistics brand",
                "brand_id": "giao_hang_nhanh",
                "canonical_name": "Giao Hàng Nhanh",
                "aliases": ["ghn", "giao hang nhanh"],
                "products": ["GHN Express"],
                "domains": ["ghn.vn"],
                "ambiguous_aliases": [],
                "target_languages": ["vi"],
                "description": "Logistics brand",
            },
            "Quán Trà Sữa XYZ": {
                "is_brand": True,
                "confidence": 0.68,  # below 0.85 -> enriched (needs review)
                "reason": "Small local shop",
                "brand_id": "quan_tra_sua_xyz",
                "canonical_name": "Quán Trà Sữa XYZ",
                "aliases": ["tra sua xyz"],
                "products": [],
                "domains": [],
                "ambiguous_aliases": [],
                "target_languages": ["vi"],
                "description": "Local shop",
            },
            "Bộ Công Thương": {
                "is_brand": False,
                "confidence": 0.97,
                "reason": "Government ministry",
                "brand_id": "",
                "canonical_name": "",
                "aliases": [],
                "products": [],
                "domains": [],
                "ambiguous_aliases": [],
                "target_languages": ["vi"],
                "description": "",
            },
        }
    )

    cand_repo = _FakeCandidateRepo(pending)
    reg_repo = _FakeRegistryRepo(
        [
            {
                "brand_id": "vinfast",
                "canonical_name": "VinFast",
                "aliases": ["vinfast"],
                "products": [],
                "domains": [],
                "ambiguous_aliases": [],
                "target_languages": ["vi", "en"],
                "description": "",
            }
        ]
    )
    settings = Settings.from_environment()
    settings = Settings(
        **{
            **settings.__dict__,
            "brand_auto_register_enabled": True,
            "brand_auto_register_min_confidence": 0.85,
        }
    )

    pipeline = AutoBrandDiscoveryPipeline(
        settings=settings,
        llm_client=llm,
        candidate_repo=cand_repo,
        registry_repo=reg_repo,
    )
    summary = pipeline.run_once(limit=10)

    assert summary["processed"] == 3
    assert summary["auto_registered"] == ["giao_hang_nhanh"]
    assert summary["enriched"] == ["quán trà sữa xyz"]
    assert summary["rejected"] == ["bộ công thương"]
    assert "giao_hang_nhanh" in reg_repo.brands
    assert "quan_tra_sua_xyz" not in reg_repo.brands
    assert cand_repo.saved["giao hàng nhanh"]["status"] == "auto_registered"
    assert cand_repo.saved["quán trà sữa xyz"]["status"] == "enriched"
    assert cand_repo.saved["bộ công thương"]["status"] == "rejected"


# ---------------------------------------------------------------------------
# 4. MultilingualEntityLinker: unknown_mentions & TTL hot-reload
# ---------------------------------------------------------------------------


def test_entity_linker_extracts_unknown_mentions_and_hot_reloads(monkeypatch):
    registry = BrandRegistry(
        [
            BrandEntity(
                brand_id="vinfast",
                canonical_name="VinFast",
                aliases=["vinfast"],
            )
        ]
    )
    linker = MultilingualEntityLinker(registry=registry, use_ner=False, refresh_seconds=1)
    fake_ner_model = MagicMock()
    linker.candidate_gen._ner_model = fake_ner_model
    linker.candidate_gen._ner_initialized = True

    # Simulate Tier-4 NER emitting an UNKNOWN_ORG candidate
    monkeypatch.setattr(
        linker.candidate_gen,
        "generate_candidates",
        lambda display_text, lower_text, post_dict: [
            CandidateMention(
                brand_id="UNKNOWN_ORG",
                matched_text="Giao Hàng Nhanh",
                span=(0, 15),
                tier="tier4_ner",
                pattern_type="unknown_org",
                similarity=0.9,
                is_ambiguous=True,
            )
        ],
    )
    res = linker.link_entities(
        {"post_id": "p_unknown_1", "text": "Giao Hàng Nhanh hôm nay giao hàng cực chậm"}
    )
    assert len(res.auto_linked_brands) == 0
    assert len(res.unknown_mentions) == 1
    assert res.unknown_mentions[0]["normalized_name"] == "giao hàng nhanh"
    assert res.unknown_mentions[0]["display_name"] == "Giao Hàng Nhanh"

    # Now test TTL hot-reload preserving the existing loaded _ner_model
    t1 = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 17, 12, 5, 0, tzinfo=timezone.utc)
    versions = iter([(1, t1), (1, t1), (2, t2)])
    load_calls = {"count": 0}

    from src.storage import repositories

    monkeypatch.setattr(
        repositories.BrandRegistryRepository,
        "get_catalog_version",
        staticmethod(lambda: next(versions)),
    )

    def _fake_load_from_db():
        load_calls["count"] += 1
        return BrandRegistry(
            [
                BrandEntity(brand_id="vinfast", canonical_name="VinFast", aliases=["vinfast"]),
                BrandEntity(
                    brand_id="giao_hang_nhanh",
                    canonical_name="Giao Hàng Nhanh",
                    aliases=["giao hàng nhanh"],
                ),
            ]
        )

    monkeypatch.setattr(BrandRegistry, "load_from_db", staticmethod(_fake_load_from_db))
    linker._loaded_from_db = True

    # First check establishes baseline version (1, t1) -> reloads once
    linker._last_refresh_check = 0.0
    assert linker.refresh_if_stale() is True
    assert load_calls["count"] == 1
    assert linker.candidate_gen._ner_model is fake_ner_model

    # Second check sees identical version (1, t1) -> no reload
    linker._last_refresh_check = 0.0
    assert linker.refresh_if_stale() is False
    assert load_calls["count"] == 1

    # Third check sees new version (2, t2) -> reloads and still reuses fake_ner_model
    linker._last_refresh_check = 0.0
    assert linker.refresh_if_stale() is True
    assert load_calls["count"] == 2
    assert linker.registry.get("giao_hang_nhanh") is not None
    assert linker.candidate_gen._ner_model is fake_ner_model
