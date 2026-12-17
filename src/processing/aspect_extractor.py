"""Entity-aware Aspect & Opinion Span Extraction (ABSA) for reputation monitoring.

Extracts structured aspect mentions (``aspect``, ``term``, ``span``,
``opinion_span``, ``sentiment``, ``confidence``) from Vietnamese and English
posts without requiring PyTorch, so it runs fast inside PySpark CPU workers.

When ``target_text`` with ``[E] ... [/E]`` markers is provided (from
``TargetSentimentFormatter``), aspect extraction scopes/weights mentions by
proximity to the target brand so multi-brand posts receive entity-specific
aspect signals.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_ENTITY_TAG_RE = re.compile(r"\[E\]\s*(.*?)\s*\[/E\]")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;,\n]+")
_ENTITY_SEGMENT_SPLIT_RE = re.compile(
    r"(?:[.!?;\n]+|,\s*(?:trong khi|còn|nhưng|tuy nhiên|ngược lại|trái lại|whereas|while|however|but)\b)",
    re.IGNORECASE,
)
MAX_INPUT_CHARS = 8000

# Canonical aspect lexicon (Vietnamese + English) covering EV/automotive,
# e-commerce, ride-hailing, gaming, tech/hardware, and corporate reputation.
ASPECT_LEXICON: Dict[str, Tuple[str, ...]] = {
    "product_safety": (
        "thu hồi",
        "triệu hồi",
        "recall",
        "cháy nổ",
        "bốc cháy",
        "phát nổ",
        "tai nạn",
        "lỗi phanh",
        "mất phanh",
        "túi khí",
        "an toàn",
        "nguy hiểm",
        "độc hại",
        "ngộ độc",
        "quá nhiệt",
        "safety",
        "fire",
        "explosion",
        "brake failure",
        "airbag",
        "overheating",
        "hazard",
    ),
    "battery_hardware": (
        "lỗi pin",
        "chai pin",
        "phồng pin",
        "pin",
        "trạm sạc",
        "sạc",
        "động cơ",
        "khung gầm",
        "hệ thống lái",
        "màn hình",
        "phần cứng",
        "card đồ họa",
        "gpu",
        "chip",
        "gpu driver",
        "graphics driver",
        "driver update",
        "driver crash",
        "battery",
        "charging",
        "motor",
        "engine",
        "hardware",
        "firmware",
    ),
    "product_quality": (
        "chất lượng",
        "lỗi kỹ thuật",
        "lỗi phần mềm",
        "hỏng hóc",
        "hư hỏng",
        "trục trặc",
        "sập server",
        "mất kết nối",
        "giật lag",
        "hàng giả",
        "hàng nhái",
        "kém chất lượng",
        "defective",
        "broken",
        "malfunction",
        "bug",
        "crash",
        "glitch",
        "server down",
        "lag",
        "counterfeit",
        "quality",
    ),
    "customer_service": (
        "bảo hành",
        "chăm sóc khách hàng",
        "cskh",
        "tổng đài",
        "hỗ trợ khách hàng",
        "hoàn tiền",
        "đổi trả",
        "khiếu nại",
        "phản hồi chậm",
        "thái độ nhân viên",
        "phục vụ",
        "warranty",
        "customer service",
        "customer support",
        "refund",
        "return policy",
        "complaint",
        "support",
    ),
    "pricing_fees": (
        "tăng giá",
        "giá bán",
        "giá cả",
        "chiết khấu",
        "phụ phí",
        "phí sàn",
        "hoa hồng",
        "thu phí",
        "đội giá",
        "cắt cổ",
        "pricing",
        "price hike",
        "overcharge",
        "hidden fee",
        "commission",
        "subscription",
        "fee",
        "price",
    ),
    "delivery_operations": (
        "giao hàng",
        "vận chuyển",
        "shipper",
        "tài xế",
        "hủy chuyến",
        "giao chậm",
        "mất hàng",
        "thất lạc",
        "gián đoạn",
        "tắc nghẽn",
        "ngừng hoạt động",
        "đình công",
        "delivery",
        "shipping",
        "driver",
        "outage",
        "downtime",
        "delay",
        "supply chain",
        "cancellation",
    ),
    "security_privacy": (
        "lộ dữ liệu",
        "rò rỉ dữ liệu",
        "rò rỉ thông tin",
        "lộ thông tin",
        "bảo mật",
        "mất tài khoản",
        "khóa tài khoản",
        "bị hack",
        "tấn công mạng",
        "đánh cắp dữ liệu",
        "data breach",
        "data leak",
        "privacy",
        "security",
        "hacked",
        "cyberattack",
        "account takeover",
        "phishing",
    ),
    "legal_compliance": (
        "khởi kiện",
        "kiện tụng",
        "vụ kiện",
        "điều tra",
        "xử phạt",
        "vi phạm pháp luật",
        "bản quyền",
        "lừa đảo",
        "gian lận",
        "trốn thuế",
        "độc quyền",
        "lawsuit",
        "sued",
        "investigation",
        "regulator",
        "fined",
        "heavy fine",
        "regulatory fine",
        "penalty",
        "fraud",
        "scam",
        "antitrust",
        "copyright",
        "violation",
    ),
    "leadership_ethics": (
        "lãnh đạo",
        "chủ tịch",
        "giám đốc",
        "ceo",
        "phát ngôn",
        "bê bối",
        "tẩy chay",
        "phân biệt đối xử",
        "môi trường",
        "ô nhiễm",
        "sa thải",
        "boycott",
        "scandal",
        "executive",
        "discrimination",
        "layoff",
        "ethics",
        "pollution",
        "controversy",
    ),
    "promotion_content": (
        "quảng cáo",
        "seeding",
        "hút máu",
        "gacha",
        "bản cập nhật",
        "cập nhật",
        "sự kiện",
        "pay to win",
        "pay-to-win",
        "microtransaction",
        "monetization",
        "advertisement",
        "marketing",
        "nerf",
        "ban wave",
    ),
}

# Local opinion cues for opinion span extraction & polarity detection.
NEGATIVE_OPINION_CUES: Tuple[str, ...] = (
    "nghiêm trọng",
    "tệ hại",
    "rất tệ",
    "quá tệ",
    "kém chất lượng",
    "quá kém",
    "thất vọng",
    "phẫn nộ",
    "bức xúc",
    "tẩy chay",
    "lừa đảo",
    "nguy hiểm",
    "tồi tệ",
    "chậm trễ",
    "vô trách nhiệm",
    "đắt đỏ",
    "quá đắt",
    "hỏng",
    "lỗi",
    "sập",
    "tệ",
    "kém",
    "chán",
    "bực mình",
    "terrible",
    "awful",
    "horrible",
    "worst",
    "broken",
    "defective",
    "dangerous",
    "severe",
    "critical",
    "disappointed",
    "outraged",
    "unacceptable",
    "scam",
    "overpriced",
    "slow",
    "poor",
    "bad",
    "fail",
    "failed",
)

POSITIVE_OPINION_CUES: Tuple[str, ...] = (
    "rất tốt",
    "xuất sắc",
    "tuyệt vời",
    "hài lòng",
    "ổn định",
    "nhanh chóng",
    "chuyên nghiệp",
    "uy tín",
    "đáng tin cậy",
    "an toàn",
    "chất lượng cao",
    "giá tốt",
    "hợp lý",
    "tốt",
    "đẹp",
    "mượt",
    "nhanh",
    "excellent",
    "great",
    "amazing",
    "reliable",
    "smooth",
    "fast",
    "helpful",
    "satisfied",
    "good",
    "safe",
    "affordable",
    "improved",
)

NEGATION_CUES: Tuple[str, ...] = (
    "không",
    "chưa",
    "chẳng",
    "đừng",
    "thiếu",
    "not",
    "no",
    "never",
    "without",
    "hardly",
)

# Inherently negative aspect terms where the mention itself implies a defect/issue.
INHERENTLY_NEGATIVE_TERMS = frozenset(
    {
        "thu hồi",
        "triệu hồi",
        "recall",
        "cháy nổ",
        "bốc cháy",
        "phát nổ",
        "tai nạn",
        "lỗi phanh",
        "mất phanh",
        "nguy hiểm",
        "độc hại",
        "ngộ độc",
        "quá nhiệt",
        "brake failure",
        "overheating",
        "hazard",
        "lỗi pin",
        "chai pin",
        "phồng pin",
        "lỗi kỹ thuật",
        "lỗi phần mềm",
        "hỏng hóc",
        "hư hỏng",
        "trục trặc",
        "sập server",
        "mất kết nối",
        "giật lag",
        "hàng giả",
        "hàng nhái",
        "kém chất lượng",
        "defective",
        "broken",
        "malfunction",
        "bug",
        "crash",
        "glitch",
        "server down",
        "counterfeit",
        "phản hồi chậm",
        "tăng giá",
        "đội giá",
        "cắt cổ",
        "price hike",
        "overcharge",
        "hidden fee",
        "hủy chuyến",
        "giao chậm",
        "mất hàng",
        "thất lạc",
        "gián đoạn",
        "tắc nghẽn",
        "ngừng hoạt động",
        "đình công",
        "outage",
        "downtime",
        "delay",
        "lộ dữ liệu",
        "rò rỉ dữ liệu",
        "rò rỉ thông tin",
        "lộ thông tin",
        "mất tài khoản",
        "khóa tài khoản",
        "bị hack",
        "tấn công mạng",
        "đánh cắp dữ liệu",
        "data breach",
        "data leak",
        "hacked",
        "cyberattack",
        "account takeover",
        "phishing",
        "khởi kiện",
        "kiện tụng",
        "vụ kiện",
        "điều tra",
        "xử phạt",
        "vi phạm pháp luật",
        "lừa đảo",
        "gian lận",
        "trốn thuế",
        "lawsuit",
        "sued",
        "investigation",
        "fine",
        "penalty",
        "fraud",
        "scam",
        "violation",
        "bê bối",
        "tẩy chay",
        "phân biệt đối xử",
        "ô nhiễm",
        "sa thải",
        "boycott",
        "scandal",
        "discrimination",
        "layoff",
        "pollution",
        "hút máu",
        "pay to win",
        "pay-to-win",
    }
)


def _compile_terms(terms: Sequence[str]) -> re.Pattern[str]:
    ordered = sorted(set(terms), key=len, reverse=True)
    parts = [rf"(?<!\w){re.escape(term)}(?!\w)" for term in ordered]
    return re.compile("|".join(parts), re.IGNORECASE)


_ASPECT_PATTERNS: Dict[str, re.Pattern[str]] = {
    aspect: _compile_terms(terms) for aspect, terms in ASPECT_LEXICON.items()
}
_NEG_OPINION_RE = _compile_terms(NEGATIVE_OPINION_CUES)
_POS_OPINION_RE = _compile_terms(POSITIVE_OPINION_CUES)
_NEGATION_RE = _compile_terms(NEGATION_CUES)


@dataclass(frozen=True)
class AspectMention:
    """One extracted aspect + optional opinion span for a post/entity."""

    aspect: str
    term: str
    span: Tuple[int, int]
    opinion_span: Optional[str]
    sentiment: str  # "negative" | "neutral" | "positive"
    confidence: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "aspect": self.aspect,
            "term": self.term,
            "span": [self.span[0], self.span[1]],
            "opinion_span": self.opinion_span,
            "sentiment": self.sentiment,
            "confidence": round(float(self.confidence), 4),
        }


def _strip_entity_markers(target_text: str) -> Tuple[str, List[Tuple[int, int]]]:
    """Strip ``[E] ... [/E]`` tags while recording target entity spans."""
    cleaned_parts: List[str] = []
    entity_spans: List[Tuple[int, int]] = []
    cursor = 0
    out_len = 0
    for match in _ENTITY_TAG_RE.finditer(target_text):
        prefix = target_text[cursor : match.start()]
        cleaned_parts.append(prefix)
        out_len += len(prefix)
        entity_text = match.group(1)
        start = out_len
        cleaned_parts.append(entity_text)
        out_len += len(entity_text)
        entity_spans.append((start, out_len))
        cursor = match.end()
    cleaned_parts.append(target_text[cursor:])
    return "".join(cleaned_parts), entity_spans


def _clause_bounds(text: str, start: int, end: int) -> Tuple[int, int]:
    """Return the sentence/clause bounds surrounding ``[start, end]``."""
    left = 0
    for match in _CLAUSE_SPLIT_RE.finditer(text, 0, start):
        left = match.end()
    right_match = _CLAUSE_SPLIT_RE.search(text, end)
    right = right_match.start() if right_match else len(text)
    return left, right


def _find_opinion(
    text: str,
    start: int,
    end: int,
    matched_term: str,
    default_sentiment: str,
) -> Tuple[Optional[str], str, bool]:
    """Locate the closest opinion cue in the same clause and infer polarity."""
    clause_start, clause_end = _clause_bounds(text, start, end)
    # Cap window to 80 chars on each side of the aspect term.
    win_start = max(clause_start, start - 80)
    win_end = min(clause_end, end + 80)
    window = text[win_start:win_end]
    rel_center = ((start + end) / 2.0) - win_start

    candidates: List[Tuple[float, str, str, int]] = []
    for match in _NEG_OPINION_RE.finditer(window):
        dist = abs(((match.start() + match.end()) / 2.0) - rel_center)
        candidates.append((dist, "negative", match.group(0), match.start()))
    for match in _POS_OPINION_RE.finditer(window):
        dist = abs(((match.start() + match.end()) / 2.0) - rel_center)
        candidates.append((dist, "positive", match.group(0), match.start()))

    if candidates:
        candidates.sort(key=lambda item: (item[0], -len(item[2])))
        _, polarity, cue_text, cue_rel_start = candidates[0]
        # Check for negation immediately preceding the opinion cue (within 20 chars).
        prefix = window[max(0, cue_rel_start - 20) : cue_rel_start]
        neg_match = None
        for nm in _NEGATION_RE.finditer(prefix):
            neg_match = nm
        if neg_match is not None:
            polarity = "negative" if polarity == "positive" else "neutral"
            opinion_span = window[
                max(0, cue_rel_start - 20) + neg_match.start() : cue_rel_start + len(cue_text)
            ].strip()
        else:
            opinion_span = cue_text.strip()
        return opinion_span, polarity, True

    if matched_term.lower() in INHERENTLY_NEGATIVE_TERMS:
        return matched_term, "negative", True

    fallback = default_sentiment if default_sentiment in {"negative", "neutral", "positive"} else "neutral"
    return None, fallback, False


class AspectExtractor:
    """Fast rule + lexicon + entity-proximity ABSA extractor."""

    def __init__(
        self,
        lexicon: Optional[Mapping[str, Sequence[str]]] = None,
        *,
        max_aspects: int = 6,
    ) -> None:
        if lexicon is not None:
            self._patterns = {
                aspect: _compile_terms(terms) for aspect, terms in lexicon.items() if terms
            }
        else:
            self._patterns = _ASPECT_PATTERNS
        self.max_aspects = max(1, int(max_aspects))

    def extract(
        self,
        text: str,
        *,
        target_text: Optional[str] = None,
        default_sentiment: str = "neutral",
        scope_to_entity: bool = False,
    ) -> List[AspectMention]:
        """Extract up to ``max_aspects`` structured aspect mentions.

        When ``scope_to_entity=True`` and ``target_text`` contains ``[E]...[/E]``
        markers (multi-brand posts), only clauses/sentences mentioning the
        marked entity are scanned so aspects do not leak across brands.
        """
        if not text and not target_text:
            return []

        entity_spans: List[Tuple[int, int]] = []
        if target_text and "[E]" in target_text:
            norm_target = unicodedata.normalize("NFC", target_text)[:MAX_INPUT_CHARS]
            if scope_to_entity:
                segments = [
                    seg.strip()
                    for seg in _ENTITY_SEGMENT_SPLIT_RE.split(norm_target)
                    if seg.strip()
                ]
                focused = [seg for seg in segments if "[E]" in seg]
                if focused:
                    norm_target = " . ".join(focused)
            working_text, entity_spans = _strip_entity_markers(norm_target)
        else:
            working_text = unicodedata.normalize("NFC", text or "")[:MAX_INPUT_CHARS]

        if not working_text.strip():
            return []

        best_by_aspect: Dict[str, AspectMention] = {}

        for aspect, pattern in self._patterns.items():
            for match in pattern.finditer(working_text):
                start, end = match.start(), match.end()
                term = match.group(0)
                opinion_span, sentiment, has_cue = _find_opinion(
                    working_text, start, end, term, default_sentiment
                )

                # Base confidence from match specificity + opinion cue + entity proximity.
                confidence = 0.65
                if len(term) >= 7 or " " in term:
                    confidence += 0.10
                if has_cue:
                    confidence += 0.12

                if entity_spans:
                    min_dist = min(
                        0
                        if not (end < es or start > ee)
                        else min(abs(start - ee), abs(es - end))
                        for es, ee in entity_spans
                    )
                    if min_dist <= 80:
                        confidence += 0.10
                    elif min_dist > 220:
                        confidence -= 0.15

                confidence = max(0.30, min(0.99, confidence))
                candidate = AspectMention(
                    aspect=aspect,
                    term=term,
                    span=(start, end),
                    opinion_span=opinion_span,
                    sentiment=sentiment,
                    confidence=confidence,
                )
                prev = best_by_aspect.get(aspect)
                if prev is None or candidate.confidence > prev.confidence:
                    best_by_aspect[aspect] = candidate

        ranked = sorted(
            best_by_aspect.values(),
            key=lambda item: (-item.confidence, item.span[0]),
        )
        return ranked[: self.max_aspects]
