"""XLM-RoBERTa NER wrapper for Tier 4 entity detection.

Loads a pre-trained multilingual NER model (Davlan/xlm-roberta-base-ner-hrl)
and exposes a simple interface to extract ORG / MISC entity spans from text.

The module uses a lazy-load singleton pattern so the model is only loaded
once per process (heavy: ~1.1 GB of fp32 weights). It degrades gracefully to
the original heuristic regex fallback when ``transformers`` / ``torch`` is not
installed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from src.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy singleton
# ---------------------------------------------------------------------------
_pipeline_instance = None
_pipeline_load_attempted = False

# Default model — can be overridden via NERModel(model_name=...)
DEFAULT_MODEL = "Davlan/xlm-roberta-base-ner-hrl"

# NER labels we care about for brand / org detection
TARGET_LABELS = {"ORG", "MISC"}

# Models spell labels differently (e.g. ORGANIZATION/MISCELLANEOUS vs ORG/MISC).
# Normalise to the short form so downstream tiers stay stable across backbones.
LABEL_ALIASES = {
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "MISCELLANEOUS": "MISC",
    "LOCATION": "LOC",
    "PERSON": "PER",
}


def normalize_label(label: str) -> str:
    """Map a model-specific label to the short ORG/MISC/PER/LOC form."""
    if not isinstance(label, str):
        return ""
    upper = label.upper()
    # Defensive: aggregation_strategy="simple" returns bare groups, but a model
    # configured with "none" would return BIO tags such as "B-ORGANIZATION".
    if len(upper) > 2 and upper[1] == "-" and upper[0] in {"B", "I"}:
        upper = upper[2:]
    return LABEL_ALIASES.get(upper, upper)


# Minimum model confidence to emit a span
MIN_NER_SCORE = 0.70


@dataclass
class NERSpan:
    """A single entity span returned by the NER model."""

    text: str
    label: str          # e.g. 'ORG', 'MISC', 'PER', 'LOC'
    score: float        # model confidence [0, 1]
    start: int          # char offset in original text
    end: int            # char offset in original text (exclusive)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class NERModel:
    """Thin wrapper around a HuggingFace transformers NER pipeline.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier. Defaults to
        ``Davlan/xlm-roberta-base-ner-hrl`` (multilingual).
    device:
        ``'cpu'`` (default) or ``'cuda'``.
    min_score:
        Minimum confidence threshold to include a span in results.
    target_labels:
        Set of NER labels to keep. Defaults to ``{'ORG', 'MISC'}``.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu",
        min_score: float = MIN_NER_SCORE,
        target_labels: Optional[set] = None,
    ):
        # NER_MODEL_NAME points at a HuggingFace repo id or a local model dir.
        self.model_name = model_name or settings.ner_model_name
        self.device = device
        self.min_score = min_score
        self.target_labels = target_labels if target_labels is not None else TARGET_LABELS
        self._pipe = None
        self._available = False
        self._load()

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load(self):
        """Attempt to load the HuggingFace pipeline (lazy, once)."""
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore

            logger.info("Loading NER model: %s (device=%s)", self.model_name, self.device)
            self._pipe = hf_pipeline(
                "ner",
                model=self.model_name,
                aggregation_strategy="simple",
                device=0 if self.device == "cuda" else -1,
            )
            self._available = True
            logger.info("NER model loaded successfully.")
        except Exception as exc:  # pragma: no cover
            logger.warning(
                "Could not load NER model '%s': %s — Tier 4 will fall back to regex heuristics.",
                self.model_name,
                exc,
            )
            self._available = False

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        """True if the transformer model loaded successfully."""
        return self._available

    def predict(self, text: str) -> List[NERSpan]:
        """Run NER on ``text`` and return matching spans.

        Parameters
        ----------
        text:
            Raw (display) text — will be truncated to 512 tokens internally
            by the model tokenizer.

        Returns
        -------
        List[NERSpan]
            Spans whose label is in ``self.target_labels`` and score
            is >= ``self.min_score``, sorted by start offset.
        """
        if not self._available or not text:
            return []

        try:
            raw_results = self._pipe(text)  # type: ignore
        except Exception as exc:  # pragma: no cover
            logger.warning("NER inference error: %s", exc)
            return []

        spans: List[NERSpan] = []
        for item in raw_results:
            label = normalize_label(item.get("entity_group", item.get("entity", "")))
            score = float(item.get("score", 0.0))
            word = item.get("word", "")
            start = int(item.get("start", 0))
            end = int(item.get("end", start + len(word)))

            if label in self.target_labels and score >= self.min_score:
                spans.append(NERSpan(text=word, label=label, score=score, start=start, end=end))

        # Sort by start position
        spans.sort(key=lambda s: s.start)
        return spans

    def predict_batch(self, texts: List[str]) -> List[List[NERSpan]]:
        """Run NER on a list of texts (more efficient than calling predict() in a loop).

        Parameters
        ----------
        texts:
            List of raw display texts.

        Returns
        -------
        List[List[NERSpan]]
            One list of NERSpan per input text.
        """
        if not self._available or not texts:
            return [[] for _ in texts]

        try:
            batch_results = self._pipe(texts)  # type: ignore
        except Exception as exc:  # pragma: no cover
            logger.warning("NER batch inference error: %s", exc)
            return [[] for _ in texts]

        output: List[List[NERSpan]] = []
        for raw_results in batch_results:
            spans: List[NERSpan] = []
            for item in raw_results:
                label = normalize_label(item.get("entity_group", item.get("entity", "")))
                score = float(item.get("score", 0.0))
                word = item.get("word", "")
                start = int(item.get("start", 0))
                end = int(item.get("end", start + len(word)))

                if label in self.target_labels and score >= self.min_score:
                    spans.append(NERSpan(text=word, label=label, score=score, start=start, end=end))

            spans.sort(key=lambda s: s.start)
            output.append(spans)

        return output


# ---------------------------------------------------------------------------
# Heuristic fallback (regex) — used when NERModel is unavailable
# ---------------------------------------------------------------------------

# Regex patterns for Vietnamese organization / brand prefixes
# Strategy: match prefix (case-insensitive inline flag), then capture Title/ALLCAPS entity.
_ORG_PREFIX_RE = re.compile(
    r"(?i:công ty|tập đoàn|hãng|sàn|nhà phát hành|ứng dụng|app|platform)\s+"
    r"((?:[A-ZÀ-Ỹ][a-zA-Z0-9À-ỹ]*\.?)"        # First token: starts uppercase
    r"(?:\s+[A-ZÀ-Ỹ][a-zA-Z0-9À-ỹ]*\.?){0,2})",  # 0-2 more uppercase-starting tokens
    re.UNICODE,
)

_CAMEL_ORG_RE = re.compile(
    r"\b([A-Z][a-z]{1,10}[A-Z][a-zA-Z]{1,15})\b"  # CamelCase brand: VinFast, GameLoft
)


def heuristic_ner(text: str, min_len: int = 3) -> List[NERSpan]:
    """Pure-regex fallback when the transformer model is not available.

    Detects spans using:
    - Vietnamese org-prefix patterns (e.g. "Công ty X", "Hãng Y")
    - CamelCase brand-like tokens

    Parameters
    ----------
    text:
        Display text to scan.
    min_len:
        Minimum entity name length to include.

    Returns
    -------
    List[NERSpan]
        Detected entity spans with score=0.75 (heuristic placeholder).
    """
    spans: List[NERSpan] = []
    seen: set = set()

    for m in _ORG_PREFIX_RE.finditer(text):
        entity_text = m.group(1).strip()
        start = m.start(1)
        end = m.end(1)
        if len(entity_text) >= min_len and (start, end) not in seen:
            spans.append(NERSpan(text=entity_text, label="ORG", score=0.75, start=start, end=end))
            seen.add((start, end))

    for m in _CAMEL_ORG_RE.finditer(text):
        start, end = m.start(), m.end()
        entity_text = m.group(0)
        if len(entity_text) >= min_len and (start, end) not in seen:
            spans.append(NERSpan(text=entity_text, label="ORG", score=0.70, start=start, end=end))
            seen.add((start, end))

    spans.sort(key=lambda s: s.start)
    return spans
