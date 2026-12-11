"""Entity Disambiguation Engine: Contextual cues evaluation, feature weighting,
and confidence thresholding (0.8 auto-link, 0.5 review queue, <0.5 discard).
"""

from __future__ import annotations

import collections
import enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.processing.brand_registry import BrandEntity, BrandRegistry
from src.processing.candidate_generator import CandidateMention


class LinkingStatus(str, enum.Enum):
    """Decision status according to research threshold specification."""

    AUTO_LINKED = "auto_linked"  # link_confidence >= 0.80
    REVIEW_QUEUE = "review_queue"  # 0.50 <= link_confidence < 0.80
    DISCARDED = "discarded"  # link_confidence < 0.50


@dataclass
class DisambiguatedEntity:
    """Final linked entity result with confidence and context signals."""

    brand_id: str
    canonical_name: str
    matched_mention: str
    span: Tuple[int, int]
    link_confidence: float
    status: LinkingStatus
    match_tier: str
    pattern_type: str
    contextual_cues_found: List[str] = field(default_factory=list)
    role: str = "primary"  # 'primary' | 'secondary' | 'competitor'


class EntityDisambiguator:
    """Disambiguates candidate mentions and computes calibrated link confidence."""

    # Base confidence priors by match tier and pattern type
    BASE_SCORES: Dict[str, float] = {
        "metadata_query": 0.98,
        "metadata_domain": 1.0,
        "exact_canonical": 0.95,
        "exact_product": 0.90,
        "exact_alias": 0.88,
        "exact_alias_unaccented": 0.82,
        "exact_alias_ambiguous": 0.45,  # starts below threshold until confirmed by cues
        "fuzzy_alias_typo": 0.72,
        "ner_org_prefix": 0.82,
    }

    def __init__(self, registry: BrandRegistry, context_window_chars: int = 80):
        self.registry = registry
        self.context_window_chars = context_window_chars

    def extract_context_window(self, text: str, span: Tuple[int, int]) -> str:
        """Extract text within +/- context_window_chars around the mention span."""
        start, end = span
        if start == 0 and end == 0:
            return text.lower()  # metadata candidate, return full text
        w_start = max(0, start - self.context_window_chars)
        w_end = min(len(text), end + self.context_window_chars)
        return text[w_start:w_end].lower()

    def check_contextual_cues(
        self, brand: BrandEntity, mention: CandidateMention, context_text: str
    ) -> Tuple[List[str], bool]:
        """Check if ambiguous alias is supported by registered contextual cues using word boundaries."""
        amb_map = brand.get_ambiguous_map()
        alias_key = mention.matched_text.lower().strip()

        if alias_key not in amb_map:
            # Not an ambiguous alias
            return [], True

        amb_spec = amb_map[alias_key]
        context_words = set(context_text.split())
        found_cues = []
        for cue in amb_spec.contextual_cues:
            if " " in cue:
                # Multi-word phrase cue (e.g. 'trạm sạc', 'xe điện')
                if cue in context_text:
                    found_cues.append(cue)
            else:
                # Single-word cue (e.g. 'xe', 'pin', 'ev') must match as whole word
                if cue in context_words:
                    found_cues.append(cue)

        is_sufficient = len(found_cues) >= amb_spec.min_cues_required
        return found_cues, is_sufficient

    def compute_confidence(
        self,
        candidate: CandidateMention,
        brand: BrandEntity,
        context_text: str,
        total_brand_mentions: int,
        has_metadata_support: bool,
    ) -> Tuple[float, List[str], LinkingStatus]:
        """Compute final link_confidence [0.0 - 1.0] and decision status."""
        # Base score from tier and pattern
        if candidate.tier == "metadata" and candidate.pattern_type == "query":
            # If query keyword brand has text mentions in document, give full confidence; otherwise discard
            has_text_mention = total_brand_mentions > 1  # count includes the query candidate itself
            base = 0.95 if has_text_mention else 0.40
        else:
            score_key = f"{candidate.tier}_{candidate.pattern_type}"
            base = self.BASE_SCORES.get(score_key, 0.75)

        # Apply fuzzy similarity multiplier if fuzzy match
        if candidate.tier == "fuzzy":
            base = base * candidate.similarity

        cues_found = []
        # Check ambiguous alias constraints
        if candidate.is_ambiguous:
            cues_found, is_sufficient = self.check_contextual_cues(brand, candidate, context_text)
            if is_sufficient and cues_found:
                # Strong boost for confirming ambiguous alias
                base = 0.85 + min(0.12, 0.04 * len(cues_found))
            else:
                # Heavy penalty if ambiguous alias lacks required cues: drop below 0.50 (discarded)
                base = 0.35
        else:
            # Check domain-specific cues even for non-ambiguous to boost confidence
            all_brand_cues = []
            for amb in brand.ambiguous_aliases:
                all_brand_cues.extend(amb.contextual_cues)
            for prod in brand.products:
                all_brand_cues.append(prod)
            matched_cues = [c for c in set(all_brand_cues) if c in context_text]
            if matched_cues:
                cues_found = matched_cues[:5]
                base += min(0.08, 0.03 * len(matched_cues))

        # Metadata bonus
        if has_metadata_support and candidate.tier != "metadata":
            base += 0.10

        # Frequency bonus: repeated mentions in the same document increase confidence
        if total_brand_mentions > 1:
            base += min(0.08, 0.03 * (total_brand_mentions - 1))

        # Clamp between 0.0 and 1.0
        confidence = max(0.0, min(1.0, round(base, 4)))

        # Threshold decision
        if confidence >= 0.80:
            status = LinkingStatus.AUTO_LINKED
        elif confidence >= 0.50:
            status = LinkingStatus.REVIEW_QUEUE
        else:
            status = LinkingStatus.DISCARDED

        return confidence, cues_found, status

    def disambiguate(
        self,
        candidates: List[CandidateMention],
        full_text: str,
    ) -> List[DisambiguatedEntity]:
        """Disambiguate candidates, remove duplicates, and calculate final status."""
        if not candidates:
            return []

        # Count candidate frequency per brand
        brand_counts: Dict[str, int] = collections.defaultdict(int)
        metadata_brands: Set[str] = set()
        for c in candidates:
            brand_counts[c.brand_id] += 1
            if c.tier == "metadata":
                metadata_brands.add(c.brand_id)

        results: List[DisambiguatedEntity] = []
        # Group by brand_id to resolve strongest mention per brand
        for cand in candidates:
            # Skip metadata-only pseudo-spans in final entity span list unless no other mention exists
            brand = self.registry.get(cand.brand_id)
            if not brand:
                continue

            context = self.extract_context_window(full_text, cand.span)
            conf, cues, status = self.compute_confidence(
                candidate=cand,
                brand=brand,
                context_text=context,
                total_brand_mentions=brand_counts[cand.brand_id],
                has_metadata_support=cand.brand_id in metadata_brands,
            )

            results.append(
                DisambiguatedEntity(
                    brand_id=cand.brand_id,
                    canonical_name=brand.canonical_name,
                    matched_mention=cand.matched_text,
                    span=cand.span,
                    link_confidence=conf,
                    status=status,
                    match_tier=cand.tier,
                    pattern_type=cand.pattern_type,
                    contextual_cues_found=cues,
                )
            )

        return results
