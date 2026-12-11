"""Target-dependent Sentiment preparation: special token marking [E] ... [/E]
and multi-record entity formatting for competitive reputation analysis.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.models.entity_disambiguation import DisambiguatedEntity, LinkingStatus


@dataclass
class TargetDependentRecord:
    """Formatted article record tailored to a specific entity for sentiment scoring."""

    brand_id: str
    canonical_name: str
    role: str  # 'primary' | 'secondary' | 'competitor'
    target_text: str  # Text with [E] ... [/E] enclosing the target brand
    link_confidence: float
    is_multi_brand: bool
    all_mentioned_brands: List[str]


class TargetSentimentFormatter:
    """Formats texts and creates separate scoring instances for multiple brands."""

    START_TAG = "[E]"
    END_TAG = "[/E]"

    @staticmethod
    def assign_roles(
        entities: List[DisambiguatedEntity], primary_brand_hint: Optional[str] = None
    ) -> Dict[str, str]:
        """Assign primary / secondary / competitor roles across linked brands.

        The primary brand is determined by:
        1. Explicit hint (e.g. from brand_query or URL metadata) if present.
        2. Highest mention frequency in text.
        3. First appearing brand in the text.
        """
        if not entities:
            return {}

        brand_counts: Dict[str, int] = collections.defaultdict(int)
        brand_first_span: Dict[str, int] = {}

        for ent in entities:
            brand_counts[ent.brand_id] += 1
            start = ent.span[0]
            if ent.brand_id not in brand_first_span or start < brand_first_span[ent.brand_id]:
                brand_first_span[ent.brand_id] = start

        # Determine primary brand
        if primary_brand_hint and primary_brand_hint in brand_counts:
            primary_id = primary_brand_hint
        else:
            # Sort by count desc, then first span asc
            sorted_brands = sorted(
                brand_counts.keys(), key=lambda b: (-brand_counts[b], brand_first_span[b])
            )
            primary_id = sorted_brands[0]

        roles: Dict[str, str] = {}
        for brand_id in brand_counts.keys():
            if brand_id == primary_id:
                roles[brand_id] = "primary"
            else:
                roles[brand_id] = "competitor"

        return roles

    def format_target_text(
        self, text: str, target_brand_id: str, entities: List[DisambiguatedEntity]
    ) -> str:
        """Enclose occurrences of target_brand_id with [E] ... [/E].

        If the post only mentions one brand, wraps that brand or leaves clean.
        For multi-brand posts, wrapping isolates the entity for the XLM-RoBERTa encoder.
        """
        # Collect valid spans for target_brand_id
        target_spans: List[Tuple[int, int]] = []
        for ent in entities:
            if ent.brand_id == target_brand_id and ent.span != (0, 0):
                target_spans.append(ent.span)

        if not target_spans:
            # If matched via metadata without text span, prepend entity context
            return f"{self.START_TAG} {target_brand_id.title()} {self.END_TAG} {text}"

        # De-duplicate and filter overlapping spans (prefer longer span)
        sorted_spans = sorted(list(set(target_spans)), key=lambda s: (s[0], -(s[1] - s[0])))
        non_overlapping: List[Tuple[int, int]] = []
        for s, e in sorted_spans:
            if not any(s >= ns and e <= ne for ns, ne in non_overlapping):
                non_overlapping.append((s, e))

        # Sort spans in reverse order so inserting tags doesn't offset subsequent indices
        target_spans = sorted(non_overlapping, key=lambda s: s[0], reverse=True)

        marked_text = text
        for start, end in target_spans:
            # Ensure valid bounds
            if 0 <= start <= end <= len(marked_text):
                mention_text = marked_text[start:end]
                wrapped = f"{self.START_TAG} {mention_text} {self.END_TAG}"
                marked_text = marked_text[:start] + wrapped + marked_text[end:]

        return marked_text

    def prepare_records(
        self,
        post_dict: Dict[str, Any],
        linked_entities: List[DisambiguatedEntity],
        include_review_queue: bool = False,
    ) -> List[TargetDependentRecord]:
        """Convert a single post into separate target records (1 per linked brand)."""
        raw_text = post_dict.get("text", "")

        # Filter by status
        valid_statuses = {LinkingStatus.AUTO_LINKED}
        if include_review_queue:
            valid_statuses.add(LinkingStatus.REVIEW_QUEUE)

        active_entities = [e for e in linked_entities if e.status in valid_statuses]
        if not active_entities:
            return []

        # Find unique brands
        unique_brands = list({e.brand_id: e for e in active_entities}.values())
        all_brand_ids = [b.brand_id for b in unique_brands]
        is_multi_brand = len(all_brand_ids) > 1

        # Detect primary hint
        brand_query = str(post_dict.get("brand_query", "")).lower()
        hint = None
        for b in unique_brands:
            if b.canonical_name.lower() in brand_query:
                hint = b.brand_id
                break

        roles = self.assign_roles(active_entities, primary_brand_hint=hint)

        records: List[TargetDependentRecord] = []
        for brand_ent in unique_brands:
            bid = brand_ent.brand_id
            target_text = self.format_target_text(raw_text, bid, active_entities)
            # Take max confidence among all mentions of this brand
            brand_conf = max(e.link_confidence for e in active_entities if e.brand_id == bid)

            records.append(
                TargetDependentRecord(
                    brand_id=bid,
                    canonical_name=brand_ent.canonical_name,
                    role=roles.get(bid, "secondary"),
                    target_text=target_text,
                    link_confidence=brand_conf,
                    is_multi_brand=is_multi_brand,
                    all_mentioned_brands=all_brand_ids,
                )
            )

        return records
