"""Target-dependent Sentiment preparation: special token marking [E] ... [/E]
and multi-record entity formatting for competitive reputation analysis.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.models.entity_disambiguation import DisambiguatedEntity, LinkingStatus

_ENTITY_MARKER_RE = re.compile(r"\[E\]\s*(.*?)\s*\[/E\]")
_SEGMENT_SPLIT_RE = re.compile(
    r"(?:[.!?;\n]+|,\s*(?:trong khi|còn|nhưng|tuy nhiên|ngược lại|trái lại|whereas|while|however|but)\b)",
    re.IGNORECASE,
)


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

    @staticmethod
    def _resolve_spans_in_text(
        text: str, target_brand_id: str, entities: List[DisambiguatedEntity]
    ) -> List[Tuple[int, int]]:
        """Resolve entity spans safely against ``text``.

        Upstream tiers compute offsets on ``lower_text`` (Tier 2/3) or
        ``display_text`` (Tier 4), which can shift relative to raw text when
        URLs, hashtags, newlines, or teencode are normalized. Verify each span
        against ``matched_mention`` first and re-anchor via word-boundary regex
        when offsets no longer align.
        """
        resolved: List[Tuple[int, int]] = []
        text_len = len(text)
        for ent in entities:
            if ent.brand_id != target_brand_id or ent.span == (0, 0):
                continue
            start, end = ent.span
            mention = (ent.matched_mention or "").strip()
            if (
                0 <= start < end <= text_len
                and (not mention or text[start:end].lower() == mention.lower())
            ):
                resolved.append((start, end))
                continue
            if mention:
                pattern = re.compile(
                    rf"(?<!\w){re.escape(mention)}(?!\w)", re.IGNORECASE
                )
                matches = [(m.start(), m.end()) for m in pattern.finditer(text)]
                if matches:
                    # Prefer the occurrence closest to the original offset.
                    closest = min(matches, key=lambda span: abs(span[0] - start))
                    resolved.append(closest)
        return resolved

    def format_target_text(
        self, text: str, target_brand_id: str, entities: List[DisambiguatedEntity]
    ) -> str:
        """Enclose occurrences of target_brand_id with [E] ... [/E].

        If the post only mentions one brand, wraps that brand or leaves clean.
        For multi-brand posts, wrapping isolates the entity for downstream
        context scoping and auditability.
        """
        target_spans = self._resolve_spans_in_text(text, target_brand_id, entities)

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

    @staticmethod
    def extract_entity_context(
        target_text: str, *, is_multi_brand: bool = False
    ) -> str:
        """Return classifier-ready text with ``[E] ... [/E]`` markers stripped.

        Because the Phase-B XLM-RoBERTa model was not trained with ``[E]``
        special tokens, stripping markers avoids tokenizing literal brackets.
        For multi-brand posts, keeps only the sentence/clause segments that
        mention the marked target brand so each brand is scored on its own
        context instead of receiving identical predictions.
        """
        if not target_text:
            return ""
        if is_multi_brand and "[E]" in target_text:
            segments = [seg.strip() for seg in _SEGMENT_SPLIT_RE.split(target_text) if seg.strip()]
            focused = [seg for seg in segments if "[E]" in seg]
            if focused:
                cleaned = " ".join(_ENTITY_MARKER_RE.sub(r"\1", seg) for seg in focused)
                return re.sub(r"\s+", " ", cleaned).strip()
        cleaned = _ENTITY_MARKER_RE.sub(r"\1", target_text)
        return re.sub(r"\s+", " ", cleaned).strip()

    def prepare_records(
        self,
        post_dict: Dict[str, Any],
        linked_entities: List[DisambiguatedEntity],
        include_review_queue: bool = False,
        display_text: Optional[str] = None,
    ) -> List[TargetDependentRecord]:
        """Convert a single post into separate target records (1 per linked brand)."""
        base_text = display_text if display_text is not None else str(post_dict.get("text", ""))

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
            target_text = self.format_target_text(base_text, bid, active_entities)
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
