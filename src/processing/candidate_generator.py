"""Candidate Generation Engine: Cascade Tier 1 (Metadata) -> Tier 2 (Exact Aho-Corasick)
-> Tier 3 (Fuzzy Matching) -> Tier 4 (XLM-RoBERTa NER with heuristic fallback).
"""

from __future__ import annotations

import collections
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from src.config import settings
from src.processing.brand_registry import BrandRegistry
from src.processing.ner_model import NERModel, heuristic_ner

logger = logging.getLogger(__name__)

# Try importing pyahocorasick or rapidfuzz if available
try:
    import ahocorasick  # type: ignore

    HAS_PYAHOCORASICK = True
except ImportError:
    HAS_PYAHOCORASICK = False

try:
    from rapidfuzz import fuzz  # type: ignore

    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False


@dataclass
class CandidateMention:
    """Represents an extracted brand mention candidate before disambiguation."""

    brand_id: str
    matched_text: str
    span: Tuple[int, int]  # (start_char, end_char) in normalized text
    tier: str  # 'metadata' | 'exact' | 'fuzzy' | 'ner'
    pattern_type: str  # 'canonical' | 'alias' | 'product' | 'hashtag' | 'domain' | 'query'
    similarity: float = 1.0
    is_ambiguous: bool = False


# Pure Python Aho-Corasick implementation as zero-dependency fallback
class PurePythonAhoCorasick:
    """Zero-dependency pure Python Trie & Aho-Corasick automaton."""

    def __init__(self):
        self.trie: List[Dict[str, int]] = [{}]
        self.output: List[List[Tuple[str, str, str, bool]]] = [[]]
        self.fail: List[int] = [0]
        self.is_built: bool = False

    def add_word(self, word: str, value: Tuple[str, str, str, bool]):
        node = 0
        for char in word:
            if char not in self.trie[node]:
                self.trie[node][char] = len(self.trie)
                self.trie.append({})
                self.output.append([])
                self.fail.append(0)
            node = self.trie[node][char]
        self.output[node].append(value)
        self.is_built = False

    def make_automaton(self):
        queue = collections.deque()
        for char, nxt in self.trie[0].items():
            self.fail[nxt] = 0
            queue.append(nxt)

        while queue:
            r = queue.popleft()
            for char, s in self.trie[r].items():
                queue.append(s)
                state = self.fail[r]
                while state > 0 and char not in self.trie[state]:
                    state = self.fail[state]
                if char in self.trie[state] and self.trie[state][char] != s:
                    self.fail[s] = self.trie[state][char]
                else:
                    self.fail[s] = 0
                self.output[s].extend(self.output[self.fail[s]])
        self.is_built = True

    def iter(self, text: str):
        if not self.is_built:
            self.make_automaton()
        node = 0
        for i, char in enumerate(text):
            while node > 0 and char not in self.trie[node]:
                node = self.fail[node]
            if char in self.trie[node]:
                node = self.trie[node][char]
            else:
                node = 0
            if self.output[node]:
                for val in self.output[node]:
                    pattern = val[0]
                    start_idx = i - len(pattern) + 1
                    yield (i, val)


def levenshtein_similarity(s1: str, s2: str) -> float:
    """Pure-python fallback Levenshtein similarity [0.0 - 1.0]."""
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0

    len1, len2 = len(s1), len(s2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # deletion
                dp[i][j - 1] + 1,  # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
    max_len = max(len1, len2)
    return 1.0 - (dp[len1][len2] / max_len)


class CandidateGenerator:
    """Orchestrates candidate generation across the 4 tiers.

    Parameters
    ----------
    registry:
        Loaded BrandRegistry instance.
    ner_model:
        Optional pre-constructed NERModel. If None, a new one is created
        with default settings (lazy-loads ``Davlan/xlm-roberta-base-ner-hrl``).
        Pass ``ner_model=None`` and set ``use_ner=False`` to skip NER entirely.
    use_ner:
        Whether to run Tier 4 NER at all. Defaults to True.
        When the NER model fails to load, heuristic regex is used automatically.
    """

    def __init__(
        self,
        registry: BrandRegistry,
        ner_model: Optional[NERModel] = None,
        use_ner: bool = True,
        enable_tier1: Optional[bool] = None,
    ):
        self.registry = registry
        self.use_ner = use_ner
        self.enable_tier1 = (
            settings.entity_linking_tier1_enabled if enable_tier1 is None else enable_tier1
        )
        self._ner_model: Optional[NERModel] = ner_model
        self._ner_initialized = ner_model is not None  # True if caller injected it
        self._init_exact_automaton()

    @property
    def ner_model(self) -> Optional[NERModel]:
        """Lazy-load NERModel on first access (avoids loading at import time)."""
        if not self.use_ner:
            return None
        if not self._ner_initialized:
            logger.info("Initializing NERModel (lazy load)…")
            self._ner_model = NERModel()
            self._ner_initialized = True
        return self._ner_model

    def _init_exact_automaton(self):
        """Build Aho-Corasick automaton from brand registry patterns."""
        patterns = self.registry.get_all_patterns()
        self.patterns = patterns

        if HAS_PYAHOCORASICK:
            self.automaton = ahocorasick.Automaton()
            for pattern, brand_id, pattern_type, is_amb in patterns:
                # Store (pattern, brand_id, pattern_type, is_amb)
                self.automaton.add_word(pattern, (pattern, brand_id, pattern_type, is_amb))
            self.automaton.make_automaton()
            self.use_c_automaton = True
        else:
            self.automaton = PurePythonAhoCorasick()
            for pattern, brand_id, pattern_type, is_amb in patterns:
                self.automaton.add_word(pattern, (pattern, brand_id, pattern_type, is_amb))
            self.automaton.make_automaton()
            self.use_c_automaton = False

    def is_word_boundary(self, text: str, start: int, end: int) -> bool:
        """Check if span [start:end] forms complete word boundary."""
        # Check preceding character
        if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
            return False
        # Check succeeding character
        if end < len(text) and (text[end].isalnum() or text[end] == "_"):
            return False
        return True

    def generate_tier1_metadata(self, post_dict: Dict[str, Any]) -> List[CandidateMention]:
        """Tier 1: Metadata matching (URL, brand_query, author_name)."""
        candidates: List[CandidateMention] = []

        brand_query = str(post_dict.get("brand_query", "")).lower()
        url = str(post_dict.get("url", "")).lower()

        for brand in self.registry.all_brands():
            # Check domain in URL
            for domain in brand.domains:
                if domain in url:
                    candidates.append(
                        CandidateMention(
                            brand_id=brand.brand_id,
                            matched_text=domain,
                            span=(0, 0),
                            tier="metadata",
                            pattern_type="domain",
                            similarity=1.0,
                            is_ambiguous=False,
                        )
                    )
                    break

            # Check query string
            if brand.canonical_name.lower() in brand_query:
                candidates.append(
                    CandidateMention(
                        brand_id=brand.brand_id,
                        matched_text=brand.canonical_name,
                        span=(0, 0),
                        tier="metadata",
                        pattern_type="query",
                        similarity=1.0,
                        is_ambiguous=False,
                    )
                )

        return candidates

    def generate_tier2_exact(self, lower_text: str) -> List[CandidateMention]:
        """Tier 2: Aho-Corasick exact dictionary matching."""
        candidates: List[CandidateMention] = []
        if not lower_text:
            return candidates

        matches = self.automaton.iter(lower_text)
        for end_idx, (pattern, brand_id, pattern_type, is_amb) in matches:
            start_idx = end_idx - len(pattern) + 1
            # Check boundary condition to prevent substring false alarms (e.g. 'be' in 'maybe' or 'number')
            if not self.is_word_boundary(lower_text, start_idx, end_idx + 1):
                continue

            candidates.append(
                CandidateMention(
                    brand_id=brand_id,
                    matched_text=pattern,
                    span=(start_idx, end_idx + 1),
                    tier="exact",
                    pattern_type=pattern_type,
                    similarity=1.0,
                    is_ambiguous=is_amb,
                )
            )

        # De-duplicate nested spans (prefer longer span over shorter subset, e.g. 'vinfast vf8' over 'vf8')
        candidates.sort(key=lambda c: (c.span[0], -(c.span[1] - c.span[0])))
        filtered: List[CandidateMention] = []
        occupied_spans: List[Tuple[int, int, str]] = []

        for cand in candidates:
            c_start, c_end = cand.span
            overlap = False
            for o_start, o_end, o_brand in occupied_spans:
                # If exact same brand and overlapping, keep the longer one
                if c_start >= o_start and c_end <= o_end:
                    overlap = True
                    break
            if not overlap:
                filtered.append(cand)
                occupied_spans.append((c_start, c_end, cand.brand_id))

        return filtered

    def generate_tier3_fuzzy(
        self, lower_text: str, existing_candidates: List[CandidateMention]
    ) -> List[CandidateMention]:
        """Tier 3: Fuzzy matching on word n-grams (1-3 words) to catch typos/misspellings."""
        fuzzy_candidates: List[CandidateMention] = []
        occupied_spans = {c.span for c in existing_candidates if c.span != (0, 0)}

        words = lower_text.split()
        if not words:
            return fuzzy_candidates

        # Build word position spans
        word_spans = []
        curr = 0
        for w in words:
            start = lower_text.find(w, curr)
            end = start + len(w)
            word_spans.append((w, start, end))
            curr = end

        # Search candidates in registry (aliases of length >= 4)
        target_names = []
        for brand in self.registry.all_brands():
            names = [brand.canonical_name.lower()] + [a for a in brand.aliases if len(a) >= 4]
            for name in names:
                target_names.append((name, brand.brand_id, name in brand.get_ambiguous_map()))

        # Check n-grams up to 3 words
        for n in [1, 2, 3]:
            for i in range(len(word_spans) - n + 1):
                ngram_words = [word_spans[k][0] for k in range(i, i + n)]
                ngram_str = " ".join(ngram_words)
                start_char = word_spans[i][1]
                end_char = word_spans[i + n - 1][2]
                span = (start_char, end_char)

                # Skip if already matched exactly
                if any(start_char >= o[0] and end_char <= o[1] for o in occupied_spans):
                    continue

                for target, brand_id, is_amb in target_names:
                    # Length difference threshold filter
                    if abs(len(ngram_str) - len(target)) > 3:
                        continue

                    if HAS_RAPIDFUZZ:
                        sim = fuzz.ratio(ngram_str, target) / 100.0
                    else:
                        sim = levenshtein_similarity(ngram_str, target)

                    if 0.82 <= sim < 1.0:  # < 1.0 because 1.0 is handled by exact match
                        fuzzy_candidates.append(
                            CandidateMention(
                                brand_id=brand_id,
                                matched_text=ngram_str,
                                span=span,
                                tier="fuzzy",
                                pattern_type="alias_typo",
                                similarity=sim,
                                is_ambiguous=is_amb,
                            )
                        )
                        occupied_spans.add(span)
                        break

        return fuzzy_candidates

    def generate_tier4_ner(
        self, display_text: str, existing_candidates: List[CandidateMention]
    ) -> List[CandidateMention]:
        """Tier 4: XLM-RoBERTa NER (with regex heuristic fallback).

        Strategy
        --------
        1. Try XLM-RoBERTa NER pipeline → extract ORG / MISC spans.
        2. If model is unavailable, fall back to regex heuristics.
        3. For each detected span:
           a. Skip if already covered by an exact/fuzzy match.
           b. Try to link to a known brand via canonical / alias fuzzy match.
           c. If no brand matches, emit a "UNKNOWN_ORG" placeholder so the
              disambiguation stage can decide (e.g. add to review queue).
        """
        if not display_text:
            return []

        ner_candidates: List[CandidateMention] = []
        occupied_spans = {c.span for c in existing_candidates if c.span != (0, 0)}

        # ---- Step 1: Get NER spans ----------------------------------------
        model = self.ner_model  # triggers lazy load
        if model is not None and model.is_available:
            ner_spans = model.predict(display_text)
            tier_label = "ner"
        else:
            # Graceful degradation to regex heuristic
            logger.debug("NERModel unavailable — using heuristic_ner fallback for Tier 4.")
            ner_spans = heuristic_ner(display_text)
            tier_label = "ner_heuristic"

        # ---- Step 2: Map spans to known brands ----------------------------
        lower_text = display_text.lower()

        for span in ner_spans:
            start, end = span.start, span.end

            # Skip if fully covered by an upstream tier
            if any(start >= o[0] and end <= o[1] for o in occupied_spans):
                continue

            entity_lower = span.text.lower().strip()
            matched_brand_id: Optional[str] = None
            best_sim: float = 0.0
            matched_pattern_type: str = "org_ner"

            # 2a. Exact match against canonical / aliases
            for brand in self.registry.all_brands():
                if entity_lower == brand.canonical_name.lower():
                    matched_brand_id = brand.brand_id
                    best_sim = 1.0
                    matched_pattern_type = "canonical"
                    break
                for alias in brand.aliases:
                    if entity_lower == alias.lower():
                        matched_brand_id = brand.brand_id
                        best_sim = 0.95
                        matched_pattern_type = "alias"
                        break
                if matched_brand_id:
                    break

            # 2b. Fuzzy fallback if no exact hit (threshold ≥ 0.80)
            if matched_brand_id is None and len(entity_lower) >= 3:
                for brand in self.registry.all_brands():
                    candidates_names = [brand.canonical_name.lower()] + [
                        a.lower() for a in brand.aliases if len(a) >= 3
                    ]
                    for cname in candidates_names:
                        if HAS_RAPIDFUZZ:
                            from rapidfuzz import fuzz as _fuzz  # type: ignore

                            sim = _fuzz.ratio(entity_lower, cname) / 100.0
                        else:
                            sim = levenshtein_similarity(entity_lower, cname)
                        if sim >= 0.80 and sim > best_sim:
                            best_sim = sim
                            matched_brand_id = brand.brand_id
                            matched_pattern_type = "alias_ner_fuzzy"

            # 2c. Unknown entity — emit placeholder with brand_id="UNKNOWN_ORG"
            if matched_brand_id is None:
                matched_brand_id = "UNKNOWN_ORG"
                best_sim = span.score
                matched_pattern_type = "unknown_org"

            # Compute combined confidence: NER score × similarity weight
            combined_sim = round(span.score * (best_sim if best_sim > 0 else 0.75), 4)

            ner_candidates.append(
                CandidateMention(
                    brand_id=matched_brand_id,
                    matched_text=span.text,
                    span=(start, end),
                    tier=tier_label,
                    pattern_type=matched_pattern_type,
                    similarity=combined_sim,
                    is_ambiguous=(matched_brand_id == "UNKNOWN_ORG"),
                )
            )
            occupied_spans.add((start, end))

        return ner_candidates

    # Keep backward-compatible alias
    def generate_tier4_heuristics(
        self, display_text: str, existing_candidates: List[CandidateMention]
    ) -> List[CandidateMention]:
        """Deprecated alias for generate_tier4_ner (kept for backward compatibility)."""
        return self.generate_tier4_ner(display_text, existing_candidates)

    def generate_candidates(
        self, display_text: str, lower_text: str, post_dict: Optional[Dict[str, Any]] = None
    ) -> List[CandidateMention]:
        """Run all 4 tiers in cascade order.

        Parameters
        ----------
        display_text:
            Original (non-lowercased) post text — needed for NER and org-prefix regex.
        lower_text:
            Lowercased, normalized text — used by Tier 2 and Tier 3.
        post_dict:
            Optional raw post metadata dict (URL, brand_query, etc.) for Tier 1.
        """
        post_dict = post_dict or {}

        # Tier 1: Metadata (optional)
        t1 = self.generate_tier1_metadata(post_dict) if self.enable_tier1 else []

        # Tier 2: Exact matching
        t2 = self.generate_tier2_exact(lower_text)

        # Tier 3: Fuzzy matching
        t3 = self.generate_tier3_fuzzy(lower_text, t2)

        # Tier 4: XLM-RoBERTa NER (with heuristic fallback)
        t4 = self.generate_tier4_ner(display_text, t2 + t3)

        return t1 + t2 + t3 + t4
