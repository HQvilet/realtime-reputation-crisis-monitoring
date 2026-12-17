"""End-to-End Multilingual Entity Recognition & Brand Linking Pipeline.
Integrates Normalization, Candidate Generation, Disambiguation, and Target-dependent formatting.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.models.entity_disambiguation import (
    DisambiguatedEntity,
    EntityDisambiguator,
    LinkingStatus,
)
from src.models.target_sentiment import TargetDependentRecord, TargetSentimentFormatter
from src.processing.brand_registry import BrandRegistry
from src.processing.candidate_generator import CandidateGenerator
from src.processing.text_normalizer import TextNormalizer

logger = logging.getLogger(__name__)
from src.config import settings

_UNKNOWN_NOISE = frozenset(
    {
        "việt nam", "viet nam", "vietnam", "hà nội", "ha noi", "hanoi",
        "tp hcm", "tphcm", "sài gòn", "sai gon", "đà nẵng", "da nang",
        "chính phủ", "chinh phu", "công an", "cong an", "bộ công an",
        "nhà nước", "nha nuoc", "quốc hội", "quoc hoi", "tòa án",
        "facebook", "youtube", "tiktok", "instagram", "reddit", "twitter",
    }
)
_ALNUM_RE = re.compile(r"[a-zA-ZÀ-ỹ]")


def _extract_unknown_mentions(
    candidates: List[Any],
    display_text: str,
    post_id: str,
    *,
    context_chars: int = 100,
) -> List[Dict[str, Any]]:
    """Extract cleaned UNKNOWN_ORG candidates with surrounding context for LLM discovery."""
    seen: set[str] = set()
    extracted: List[Dict[str, Any]] = []
    for cand in candidates:
        if getattr(cand, "brand_id", None) != "UNKNOWN_ORG":
            continue
        display = str(getattr(cand, "matched_text", "") or "").strip()
        norm = " ".join(display.lower().split())
        if len(norm) < 2 or len(norm) > 80 or norm in seen or norm in _UNKNOWN_NOISE:
            continue
        if not _ALNUM_RE.search(norm):
            continue
        seen.add(norm)
        start, end = getattr(cand, "span", (0, 0))
        ctx_start = max(0, int(start) - context_chars)
        ctx_end = min(len(display_text), int(end) + context_chars)
        context = " ".join(display_text[ctx_start:ctx_end].split())
        extracted.append(
            {
                "normalized_name": norm,
                "display_name": display,
                "score": float(getattr(cand, "similarity", 0.0) or 0.0),
                "post_id": post_id,
                "context": context,
            }
        )
    return extracted


@dataclass
class EntityLinkingResult:
    """Comprehensive output of the entity recognition and brand linking step."""

    post_id: str
    display_text: str
    normalized_text: str
    entities: List[DisambiguatedEntity] = field(default_factory=list)
    target_records: List[TargetDependentRecord] = field(default_factory=list)
    unknown_mentions: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def has_brands(self) -> bool:
        return any(e.status == LinkingStatus.AUTO_LINKED for e in self.entities)

    @property
    def auto_linked_brands(self) -> List[str]:
        return list({e.brand_id for e in self.entities if e.status == LinkingStatus.AUTO_LINKED})

    @property
    def is_multi_brand(self) -> bool:
        return len(self.auto_linked_brands) > 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "post_id": self.post_id,
            "display_text": self.display_text,
            "normalized_text": self.normalized_text,
            "has_brands": self.has_brands,
            "is_multi_brand": self.is_multi_brand,
            "auto_linked_brands": self.auto_linked_brands,
            "entities": [
                {
                    "brand_id": e.brand_id,
                    "canonical_name": e.canonical_name,
                    "matched_mention": e.matched_mention,
                    "span": e.span,
                    "confidence": e.link_confidence,
                    "status": e.status.value,
                    "tier": e.match_tier,
                    "pattern_type": e.pattern_type,
                    "cues": e.contextual_cues_found,
                }
                for e in self.entities
            ],
            "target_records": [
                {
                    "brand_id": r.brand_id,
                    "canonical_name": r.canonical_name,
                    "role": r.role,
                    "target_text": r.target_text,
                    "confidence": r.link_confidence,
                    "is_multi_brand": r.is_multi_brand,
                }
                for r in self.target_records
            ],
        }


class MultilingualEntityLinker:
    """Production-ready pipeline for multilingual brand recognition and linking."""

    def __init__(
        self,
        registry: Optional[BrandRegistry] = None,
        config_path: Optional[str | Path] = None,
        expand_teencode: bool = True,
        context_window_chars: int = 80,
        use_ner: Optional[bool] = None,
        enable_tier1: Optional[bool] = None,
        refresh_seconds: Optional[int] = None,
    ):
        self._loaded_from_db = False
        self._catalog_version: Optional[Tuple[int, Any]] = None
        self._last_refresh_check = time.monotonic()
        self.refresh_seconds = (
            settings.brand_registry_refresh_seconds
            if refresh_seconds is None
            else max(0, int(refresh_seconds))
        )
        self._context_window_chars = context_window_chars
        self._use_ner = settings.ner_enabled if use_ner is None else use_ner
        self._enable_tier1 = enable_tier1

        if registry is not None:
            self.registry = registry
        elif config_path is not None:
            self.registry = BrandRegistry.load_from_json(config_path)
        else:
            loaded = None
            try:
                from src.storage.repositories import BrandRegistryRepository

                loaded = BrandRegistry.load_from_db()
                if len(loaded) > 0:
                    self._loaded_from_db = True
                    try:
                        self._catalog_version = BrandRegistryRepository.get_catalog_version()
                    except Exception:
                        self._catalog_version = None
                    logger.info("Loaded %d active brands from PostgreSQL brand_registry", len(loaded))
                else:
                    logger.warning("PostgreSQL brand_registry returned 0 active brands")
                    loaded = None
            except Exception as exc:
                logger.warning("Could not load brand_registry from PostgreSQL (%s); checking JSON fallback", exc)

            if loaded is not None:
                self.registry = loaded
            else:
                default_path = Path(__file__).resolve().parent.parent.parent / "configs" / "brand_registry.json"
                self.registry = BrandRegistry.load_from_json(default_path) if default_path.exists() else BrandRegistry()

        self.normalizer = TextNormalizer(expand_teencode=expand_teencode)
        self.candidate_gen = CandidateGenerator(
            self.registry,
            # NER_ENABLED=false skips the ~1.1 GB transformer download and falls
            # back to the regex heuristic (Tier 4). Useful for fast smoke tests.
            use_ner=self._use_ner,
            enable_tier1=self._enable_tier1,
        )
        self.disambiguator = EntityDisambiguator(self.registry, context_window_chars=context_window_chars)
        self.target_formatter = TargetSentimentFormatter()

    def refresh_if_stale(self) -> bool:
        """Reload ``brand_registry`` from PostgreSQL when TTL expires and catalog changed."""
        if not self._loaded_from_db or self.refresh_seconds <= 0:
            return False
        now = time.monotonic()
        if now - self._last_refresh_check < self.refresh_seconds:
            return False
        self._last_refresh_check = now
        try:
            from src.storage.repositories import BrandRegistryRepository

            latest_version = BrandRegistryRepository.get_catalog_version()
            if latest_version == self._catalog_version:
                return False
            reloaded = BrandRegistry.load_from_db()
            if len(reloaded) == 0:
                return False
            # Reuse the already loaded NERModel instance to avoid reloading ~1.1 GB weights.
            existing_ner = self.candidate_gen._ner_model if self.candidate_gen._ner_initialized else None
            self.registry = reloaded
            self.candidate_gen = CandidateGenerator(
                self.registry,
                ner_model=existing_ner,
                use_ner=self._use_ner,
                enable_tier1=self._enable_tier1,
            )
            self.disambiguator = EntityDisambiguator(
                self.registry, context_window_chars=self._context_window_chars
            )
            self._catalog_version = latest_version
            logger.info("Hot-reloaded %d active brands from PostgreSQL brand_registry", len(reloaded))
            return True
        except Exception as exc:
            logger.warning("Failed to refresh brand_registry from PostgreSQL (%s)", exc)
            return False

    def link_entities(self, post_dict: Dict[str, Any]) -> EntityLinkingResult:
        """Process a single post dictionary through the end-to-end linking pipeline."""
        post_id = str(post_dict.get("post_id", "unknown"))
        raw_text = str(post_dict.get("text", ""))

        # 1. Text Normalization
        display_text, lower_text = self.normalizer.normalize(raw_text)

        # 2. Multi-tier Candidate Generation
        candidates = self.candidate_gen.generate_candidates(display_text, lower_text, post_dict)

        # 3. Disambiguation & Confidence Scoring
        entities = self.disambiguator.disambiguate(candidates, lower_text)

        # 4. Target-dependent Sentiment Preparation
        target_records = self.target_formatter.prepare_records(
            post_dict=post_dict, linked_entities=entities, include_review_queue=False
        )

        # 5. Collect UNKNOWN_ORG candidates for automatic brand discovery
        unknown_mentions = _extract_unknown_mentions(candidates, display_text, post_id)

        return EntityLinkingResult(
            post_id=post_id,
            display_text=display_text,
            normalized_text=lower_text,
            entities=entities,
            target_records=target_records,
            unknown_mentions=unknown_mentions,
        )

    def link_batch(self, posts: List[Dict[str, Any]]) -> List[EntityLinkingResult]:
        """Process a batch of posts, suitable for PySpark mapInPandas / Executor tasks."""
        return [self.link_entities(p) for p in posts]
