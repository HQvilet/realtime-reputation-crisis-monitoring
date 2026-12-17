"""Real-time streaming Topic Extraction for reputation and crisis monitoring.

Populates ``posts_scored.topics`` (JSONB) by fusing:
1. Social hashtags (``#topic``)
2. Activated crisis taxonomy labels (from Phase-B classifier)
3. Extracted domain aspects (from ``AspectExtractor``)
4. Discriminative Vietnamese/English keyphrases scored with micro-batch TF-IDF
   and early-position weighting.

Designed to be torch-free and fast inside PySpark ``mapInPandas`` workers.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"#([\w\u00C0-\u1EF9]{2,40})", re.UNICODE)
_ENTITY_MARKER_RE = re.compile(r"\[/?E\]")
_TOKEN_RE = re.compile(r"[a-zA-Z\u00C0-\u1EF9][a-zA-Z0-9\u00C0-\u1EF9_-]{1,30}", re.UNICODE)

# Compact Vietnamese + English stopword set to suppress boilerplate n-grams.
STOPWORDS = frozenset(
    {
        # Vietnamese
        "và",
        "của",
        "là",
        "có",
        "cho",
        "được",
        "trong",
        "với",
        "các",
        "một",
        "những",
        "này",
        "đó",
        "khi",
        "tại",
        "từ",
        "về",
        "đã",
        "đang",
        "sẽ",
        "không",
        "như",
        "nhưng",
        "cũng",
        "rất",
        "quá",
        "nhiều",
        "người",
        "nhiều",
        "theo",
        "sau",
        "trên",
        "dưới",
        "vào",
        "ra",
        "lại",
        "nên",
        "vì",
        "do",
        "bị",
        "còn",
        "hay",
        "hoặc",
        "nếu",
        "thì",
        "mà",
        "để",
        "đến",
        "tới",
        "qua",
        "hơn",
        "nhất",
        "vẫn",
        "chỉ",
        "tôi",
        "mình",
        "bạn",
        "họ",
        "chúng",
        "ngày",
        "năm",
        "tháng",
        "hôm",
        "nay",
        "vừa",
        "mới",
        "biết",
        "nói",
        "thấy",
        "làm",
        "muốn",
        "phải",
        "cần",
        "rằng",
        "cả",
        "mọi",
        "đây",
        "kia",
        "nào",
        "sao",
        "thế",
        "vậy",
        # English
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "has",
        "had",
        "are",
        "was",
        "were",
        "been",
        "being",
        "will",
        "would",
        "could",
        "should",
        "not",
        "but",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "all",
        "any",
        "can",
        "just",
        "about",
        "into",
        "over",
        "after",
        "before",
        "under",
        "between",
        "through",
        "during",
        "your",
        "their",
        "they",
        "them",
        "our",
        "you",
        "his",
        "her",
        "its",
        "more",
        "most",
        "some",
        "such",
        "than",
        "very",
        "also",
        "only",
        "then",
        "now",
        "out",
        "new",
        "one",
        "two",
        "said",
        "says",
    }
)


@dataclass(frozen=True)
class TopicItem:
    """One extracted topic entry stored in ``posts_scored.topics``."""

    topic: str
    source: str  # "hashtag" | "crisis_taxonomy" | "aspect" | "keyphrase"
    score: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "topic": self.topic,
            "source": self.source,
            "score": round(float(self.score), 4),
        }


def _extract_hashtags(text: str) -> List[str]:
    seen: set[str] = set()
    tags: List[str] = []
    for match in _HASHTAG_RE.finditer(text):
        tag = "#" + match.group(1).lower()
        if tag not in seen:
            seen.add(tag)
            tags.append(tag)
    return tags


def _candidate_ngrams(text: str) -> Counter[str]:
    """Generate filtered bigram/trigram (and salient unigram) candidates."""
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _ENTITY_MARKER_RE.sub(" ", cleaned)
    cleaned = _HASHTAG_RE.sub(" ", cleaned)
    tokens = [t.lower() for t in _TOKEN_RE.findall(cleaned)]
    if not tokens:
        return Counter()

    counts: Counter[str] = Counter()
    n_tokens = len(tokens)

    # Bigrams and trigrams where boundary words are not stopwords.
    for size in (2, 3):
        for i in range(0, n_tokens - size + 1):
            window = tokens[i : i + size]
            if window[0] in STOPWORDS or window[-1] in STOPWORDS:
                continue
            if all(tok in STOPWORDS for tok in window):
                continue
            phrase = " ".join(window)
            # Slight early-position weight (headline / first sentence).
            weight = 1.35 if i < 12 else 1.0
            counts[phrase] += weight

    # Fallback salient unigrams (length >= 4) if text is very short.
    if not counts:
        for i, tok in enumerate(tokens):
            if tok in STOPWORDS or len(tok) < 4:
                continue
            weight = 1.2 if i < 12 else 1.0
            counts[tok] += weight

    return counts


class TopicExtractor:
    """Extracts structured topic tags per post or micro-batch."""

    def __init__(self, *, max_topics: int = 8, max_keyphrases: int = 3) -> None:
        self.max_topics = max(1, int(max_topics))
        self.max_keyphrases = max(0, int(max_keyphrases))

    def extract_one(
        self,
        text: str,
        *,
        activated_crises: Sequence[Any] = (),
        aspects: Sequence[Any] = (),
        max_topics: Optional[int] = None,
        excluded_terms: Optional[Sequence[str]] = None,
    ) -> List[TopicItem]:
        """Extract topics for a single post."""
        return self.extract_batch(
            [text],
            activated_crises_list=[activated_crises],
            aspects_list=[aspects],
            max_topics=max_topics,
            excluded_terms_list=[excluded_terms] if excluded_terms is not None else None,
        )[0]

    def extract_batch(
        self,
        texts: Sequence[str],
        *,
        activated_crises_list: Optional[Sequence[Sequence[Any]]] = None,
        aspects_list: Optional[Sequence[Sequence[Any]]] = None,
        max_topics: Optional[int] = None,
        excluded_terms_list: Optional[Sequence[Optional[Sequence[str]]]] = None,
    ) -> List[List[TopicItem]]:
        """Extract topics for a micro-batch using batch TF-IDF for keyphrases."""
        limit = self.max_topics if max_topics is None else max(1, int(max_topics))
        n_docs = len(texts)
        if n_docs == 0:
            return []

        per_doc_ngrams = [_candidate_ngrams(text or "") for text in texts]
        # Deduplicate identical texts when computing document frequency so a
        # multi-brand post appearing once per brand does not distort IDF.
        seen_texts: set[str] = set()
        unique_docs = 0
        doc_freq: Counter[str] = Counter()
        for text, ng_counts in zip(texts, per_doc_ngrams):
            key = (text or "").strip()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            unique_docs += 1
            for phrase in ng_counts:
                doc_freq[phrase] += 1
        idf_denom_docs = max(1, unique_docs)

        results: List[List[TopicItem]] = []
        for idx, text in enumerate(texts):
            items_by_key: Dict[str, TopicItem] = {}

            def add_item(topic: str, source: str, score: float) -> None:
                norm_key = topic.strip().lower()
                if not norm_key:
                    return
                bounded = max(0.0, min(1.0, float(score)))
                prev = items_by_key.get(norm_key)
                if prev is None or bounded > prev.score:
                    items_by_key[norm_key] = TopicItem(
                        topic=topic.strip(),
                        source=source,
                        score=bounded,
                    )

            # 1. Hashtags (explicit social topic tags)
            for tag in _extract_hashtags(text or "")[:3]:
                add_item(tag, "hashtag", 0.95)

            # 2. Activated crisis taxonomy labels (excluding generic "other")
            crises = activated_crises_list[idx] if activated_crises_list else ()
            for crisis in crises:
                ctype = (
                    getattr(crisis, "crisis_type", None)
                    or (crisis.get("type") if isinstance(crisis, dict) else None)
                    or (crisis.get("crisis_type") if isinstance(crisis, dict) else None)
                )
                prob = (
                    getattr(crisis, "probability", None)
                    or (crisis.get("prob") if isinstance(crisis, dict) else None)
                    or 0.75
                )
                if ctype and str(ctype) != "other":
                    add_item(str(ctype), "crisis_taxonomy", float(prob))

            # 3. Extracted domain aspects
            aspects = aspects_list[idx] if aspects_list else ()
            for asp in aspects:
                aname = (
                    getattr(asp, "aspect", None)
                    or (asp.get("aspect") if isinstance(asp, dict) else None)
                )
                aconf = (
                    getattr(asp, "confidence", None)
                    or (asp.get("confidence") if isinstance(asp, dict) else None)
                    or 0.70
                )
                if aname:
                    add_item(str(aname), "aspect", float(aconf) * 0.92)

            # 4. Discriminative micro-batch TF-IDF keyphrases
            excluded = {
                str(term).strip().lower()
                for term in (excluded_terms_list[idx] or ())
                if str(term).strip()
            } if excluded_terms_list and idx < len(excluded_terms_list) else set()

            ng_counts = per_doc_ngrams[idx]
            if ng_counts and self.max_keyphrases > 0:
                scored_phrases: List[tuple[float, str]] = []
                for phrase, tf in ng_counts.items():
                    if excluded and any(tok in excluded for tok in phrase.split()):
                        continue
                    idf = math.log((idf_denom_docs + 1.0) / (doc_freq[phrase] + 1.0)) + 1.0
                    # Slight boost for multi-word phrases over unigrams
                    len_boost = 1.15 if " " in phrase else 1.0
                    raw_score = float(tf) * idf * len_boost
                    scored_phrases.append((raw_score, phrase))
                scored_phrases.sort(key=lambda item: (-item[0], -len(item[1]), item[1]))

                max_raw = scored_phrases[0][0] if scored_phrases else 1.0
                picked_phrases: List[str] = []
                for raw_score, phrase in scored_phrases:
                    # Skip sub-phrases already covered by a higher-scoring phrase
                    if any(phrase in existing or existing in phrase for existing in picked_phrases):
                        continue
                    norm_score = 0.55 + 0.35 * (raw_score / max(max_raw, 1e-6))
                    add_item(phrase, "keyphrase", norm_score)
                    picked_phrases.append(phrase)
                    if len(picked_phrases) >= self.max_keyphrases:
                        break

            ranked = sorted(
                items_by_key.values(),
                key=lambda item: (-item.score, item.source, item.topic),
            )
            results.append(ranked[:limit])

        return results
