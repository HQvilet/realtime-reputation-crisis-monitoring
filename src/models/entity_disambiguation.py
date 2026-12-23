"""Entity Disambiguation Engine: Heuristic, TF-IDF Semantic, and Learned ML modes.

Supports three configurable disambiguation strategies via ``DISAMBIGUATION_MODE``:
  - ``heuristic``: rule-based base priors + +/-80 char contextual cues + frequency bonus.
  - ``semantic`` (default): combines contextual cues with TF-IDF cosine similarity
    between the +/-80 char context window and each brand's profile
    (canonical_name + description + products + cues), scaling cleanly to large
    brand registries without manually enumerating every cue.
  - ``ml``: uses a trained LogisticRegression classifier on 7 candidate features
    (including semantic similarity) to output calibrated link_confidence.
"""

from __future__ import annotations

import collections
import enum
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.processing.brand_registry import BrandEntity, BrandRegistry
from src.processing.candidate_generator import CandidateMention
from src.processing.text_normalizer import remove_vietnamese_accents

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ML_DISAMBIGUATOR_PATH = REPO_ROOT / "models" / "baselines" / "entity_disambiguator_lr.joblib"
SUPPORTED_DISAMBIGUATION_MODES = ("heuristic", "semantic", "ml")


class LinkingStatus(str, enum.Enum):
    """Decision status according to research threshold specification."""

    AUTO_LINKED = "auto_linked"  # link_confidence >= 0.70
    DISCARDED = "discarded"  # link_confidence < 0.70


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
    semantic_score: float = 0.0


class EntityDisambiguator:
    """Disambiguates candidate mentions and computes calibrated link confidence."""

    # Base confidence priors by match tier and pattern type
    BASE_SCORES: Dict[str, float] = {
        "exact_canonical": 0.95,
        "exact_product": 0.90,
        "exact_alias": 0.88,
        "exact_alias_unaccented": 0.82,
        "exact_alias_ambiguous": 0.45,  # starts below threshold until confirmed by cues/semantics
        "ner_org_prefix": 0.82,
    }

    def __init__(
        self,
        registry: BrandRegistry,
        context_window_chars: int = 80,
        *,
        mode: Optional[str] = None,
        semantic_threshold: float = 0.12,
        ml_model_path: Optional[os.PathLike | str] = None,
    ):
        self.registry = registry
        self.context_window_chars = context_window_chars
        selected_mode = (mode or os.getenv("DISAMBIGUATION_MODE") or "semantic").strip().lower()
        if selected_mode not in SUPPORTED_DISAMBIGUATION_MODES:
            raise ValueError(
                f"Unsupported disambiguation mode {selected_mode!r}. "
                f"Expected one of {SUPPORTED_DISAMBIGUATION_MODES}."
            )
        self.mode = selected_mode
        self.semantic_threshold = float(semantic_threshold)
        self.ml_model_path = Path(ml_model_path) if ml_model_path else DEFAULT_ML_DISAMBIGUATOR_PATH

        self._tfidf: Optional[TfidfVectorizer] = None
        self._brand_matrix = None
        self._brand_row_idx: Dict[str, int] = {}
        self._ml_model = None

        if self.mode in ("semantic", "ml"):
            self._build_semantic_index()
        if self.mode == "ml":
            self._load_ml_model()

    # ------------------------------------------------------------------
    # Semantic TF-IDF Brand Profile Index (broadcastable, <1 MB)
    # ------------------------------------------------------------------
    @staticmethod
    def _brand_profile_text(brand: BrandEntity) -> str:
        parts: List[str] = [brand.canonical_name]
        if brand.description:
            parts.append(brand.description)
        parts.extend(brand.products)
        for amb in brand.ambiguous_aliases:
            parts.extend(amb.contextual_cues)
        raw = " ".join(p for p in parts if p).lower()
        unaccented = remove_vietnamese_accents(raw)
        return f"{raw} {unaccented}".strip()

    def _build_semantic_index(self) -> None:
        brands = list(self.registry._brands.values())
        if not brands:
            return
        docs: List[str] = []
        self._brand_row_idx = {}
        for idx, brand in enumerate(brands):
            self._brand_row_idx[brand.brand_id] = idx
            docs.append(self._brand_profile_text(brand))
        try:
            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self._brand_matrix = self._tfidf.fit_transform(docs)
        except ValueError:
            # Empty vocabulary (e.g. brand registry with blank names/descriptions)
            self._tfidf = None
            self._brand_matrix = None

    def semantic_similarity(self, brand_id: str, context_text: str) -> float:
        """Compute TF-IDF cosine similarity [0, 1] between context and brand profile."""
        if self._tfidf is None or self._brand_matrix is None:
            return 0.0
        row_idx = self._brand_row_idx.get(brand_id)
        if row_idx is None or not context_text or not context_text.strip():
            return 0.0
        query = f"{context_text.lower()} {remove_vietnamese_accents(context_text.lower())}"
        q_vec = self._tfidf.transform([query])
        if q_vec.nnz == 0:
            return 0.0
        sim = float(cosine_similarity(q_vec, self._brand_matrix[row_idx])[0, 0])
        return max(0.0, min(1.0, round(sim, 4)))

    def _load_ml_model(self) -> None:
        if not self.ml_model_path.is_file():
            logger.warning(
                "ML disambiguator artifact not found at %s; falling back to semantic mode.",
                self.ml_model_path,
            )
            return
        import joblib

        self._ml_model = joblib.load(self.ml_model_path)
        logger.info("Loaded ML entity disambiguator from %s", self.ml_model_path)

    # ------------------------------------------------------------------
    # Context & Feature Extraction
    # ------------------------------------------------------------------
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
            return [], True

        amb_spec = amb_map[alias_key]
        context_words = set(context_text.split())
        found_cues = []
        for cue in amb_spec.contextual_cues:
            if " " in cue:
                if cue in context_text:
                    found_cues.append(cue)
            else:
                if cue in context_words:
                    found_cues.append(cue)

        is_sufficient = len(found_cues) >= amb_spec.min_cues_required
        return found_cues, is_sufficient

    def extract_feature_vector(
        self,
        candidate: CandidateMention,
        brand: BrandEntity,
        context_text: str,
        total_brand_mentions: int,
        has_metadata_support: bool,
    ) -> Tuple[np.ndarray, List[str], bool, float]:
        """Extract 7 numeric features for ML disambiguation and semantic scoring."""
        score_key = f"{candidate.tier}_{candidate.pattern_type}"
        base = self.BASE_SCORES.get(score_key, 0.75)

        if candidate.is_ambiguous:
            cues_found, is_sufficient = self.check_contextual_cues(brand, candidate, context_text)
        else:
            all_brand_cues: List[str] = []
            for amb in brand.ambiguous_aliases:
                all_brand_cues.extend(amb.contextual_cues)
            all_brand_cues.extend(brand.products)
            cues_found = [c for c in set(all_brand_cues) if c in context_text][:5]
            is_sufficient = True

        sem_sim = self.semantic_similarity(brand.brand_id, context_text) if self.mode in ("semantic", "ml") else 0.0
        feats = np.array(
            [
                base,
                1.0 if candidate.is_ambiguous else 0.0,
                1.0 if is_sufficient else 0.0,
                min(1.0, len(cues_found) / 5.0),
                sem_sim,
                min(1.0, max(0, total_brand_mentions - 1) / 5.0),
                1.0 if (has_metadata_support and candidate.tier != "metadata") else 0.0,
            ],
            dtype=np.float64,
        )
        return feats, cues_found, is_sufficient, sem_sim

    def compute_confidence(
        self,
        candidate: CandidateMention,
        brand: BrandEntity,
        context_text: str,
        total_brand_mentions: int,
        has_metadata_support: bool,
    ) -> Tuple[float, List[str], LinkingStatus, float]:
        """Compute final link_confidence [0.0 - 1.0], cues, status, and semantic_score."""
        feats, cues_found, is_sufficient, sem_sim = self.extract_feature_vector(
            candidate, brand, context_text, total_brand_mentions, has_metadata_support
        )

        # ML mode: calibrated probability from trained LogisticRegression
        if self.mode == "ml" and self._ml_model is not None:
            prob = float(self._ml_model.predict_proba(feats.reshape(1, -1))[0, 1])
            confidence = max(0.0, min(1.0, round(prob, 4)))
            status = LinkingStatus.AUTO_LINKED if confidence >= 0.70 else LinkingStatus.DISCARDED
            return confidence, cues_found, status, sem_sim

        # Heuristic or Semantic mode
        base = float(feats[0])
        if candidate.is_ambiguous:
            if is_sufficient and cues_found:
                base = 0.85 + min(0.12, 0.04 * len(cues_found))
                if self.mode == "semantic" and sem_sim > 0.0:
                    base += min(0.03, 0.10 * sem_sim)
            elif self.mode == "semantic" and sem_sim >= self.semantic_threshold:
                # Semantic fallback: context closely matches brand description/products
                base = 0.76 + min(0.18, 0.45 * sem_sim)
            else:
                base = 0.35
        else:
            if cues_found:
                base += min(0.08, 0.03 * len(cues_found))
            if self.mode == "semantic" and sem_sim > 0.0:
                base += min(0.06, 0.15 * sem_sim)

        if has_metadata_support and candidate.tier != "metadata":
            base += 0.10

        if total_brand_mentions > 1:
            base += min(0.08, 0.03 * (total_brand_mentions - 1))

        confidence = max(0.0, min(1.0, round(base, 4)))
        status = LinkingStatus.AUTO_LINKED if confidence >= 0.70 else LinkingStatus.DISCARDED
        return confidence, cues_found, status, sem_sim

    def disambiguate(
        self,
        candidates: List[CandidateMention],
        full_text: str,
    ) -> List[DisambiguatedEntity]:
        """Disambiguate candidates and calculate final status."""
        if not candidates:
            return []

        brand_counts: Dict[str, int] = collections.defaultdict(int)
        metadata_brands: Set[str] = set()
        for c in candidates:
            brand_counts[c.brand_id] += 1
            if c.tier == "metadata":
                metadata_brands.add(c.brand_id)

        results: List[DisambiguatedEntity] = []
        for cand in candidates:
            brand = self.registry.get(cand.brand_id)
            if not brand:
                continue

            context = self.extract_context_window(full_text, cand.span)
            conf, cues, status, sem_sim = self.compute_confidence(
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
                    semantic_score=sem_sim,
                )
            )

        return results

    @staticmethod
    def train_ml_disambiguator(
        X: np.ndarray,
        y: np.ndarray,
        save_path: Optional[os.PathLike | str] = None,
    ):
        """Train a lightweight LogisticRegression disambiguator on candidate features."""
        from sklearn.linear_model import LogisticRegression
        import joblib

        clf = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)
        clf.fit(X, y)
        if save_path:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(clf, out)
        return clf
