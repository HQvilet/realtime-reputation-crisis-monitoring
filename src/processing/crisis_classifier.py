"""ONNX inference for the Phase-B multi-task PhoBERT classifier.

The model produced by ``notebooks/training/phase_b_phobert_domain_finetune.ipynb``
is a single PhoBERT-base-v2 encoder with three heads:

    sentiment (3 classes) | emotion (7, multi-label) | crisis (12, multi-label)

Artifacts live in ``models/phase_b_domain``:

    crisis_model_int8.onnx    quantized weights (fixed sequence length = 256)
    phase_b_config.json       label maps + training metadata (word_segmenter=pyvi)
    sentiment_calibrators.pkl Isotonic one-vs-rest calibrators (optional)
    shared_encoder_v2/        PhoBERT tokenizer files (vocab.txt, bpe.codes, ...)

Inference is deliberately torch-free: ``onnxruntime`` + the PhoBERT tokenizer
(with optional ``pyvi`` word segmentation) are enough, keeping the Spark
executor image small and startup fast.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "phase_b_domain"

ONNX_FILENAME = "crisis_model_int8.onnx"
CONFIG_FILENAME = "phase_b_config.json"
TOKENIZER_DIRNAME = "shared_encoder_v2"
SENTIMENT_CALIBRATOR_FILENAME = "sentiment_calibrators.pkl"
SPAM_CALIBRATOR_FILENAME = "spam_calibrator.pkl"

DEFAULT_MAX_LEN = 256

# Kept here so callers do not have to read the training notebook.
DEFAULT_EMOTION_TYPES = (
    "anger",
    "disgust",
    "fear",
    "sadness",
    "joy",
    "surprise",
    "neutral",
)
DEFAULT_CRISIS_TYPES = (
    "product_safety",
    "fraud",
    "data_breach",
    "legal",
    "executive_scandal",
    "discrimination",
    "ethics_env",
    "operational",
    "product_quality",
    "customer_service",
    "pricing",
    "other",
)
DEFAULT_SENTIMENT_MAP = {0: "negative", 1: "neutral", 2: "positive"}


class ModelNotAvailableError(RuntimeError):
    """Raised when the ONNX artifact or its runtime dependencies are missing."""


def model_files_present(model_dir: os.PathLike | str | None = None) -> bool:
    """True when the ONNX graph, config and tokenizer files are all on disk."""
    directory = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    tok_dir = directory / TOKENIZER_DIRNAME
    has_tokenizer = (
        (tok_dir / "vocab.txt").is_file() and (tok_dir / "bpe.codes").is_file()
    ) or (tok_dir / "tokenizer.json").is_file()
    return (
        (directory / ONNX_FILENAME).is_file()
        and (directory / CONFIG_FILENAME).is_file()
        and has_tokenizer
    )


@dataclass(frozen=True)
class ClassificationResult:
    """Post-level output of the three active heads (sentiment, emotion, crisis)."""

    sentiment_label: str
    sentiment_probs: Dict[str, float]
    neg_prob: float
    emotion_probs: Dict[str, float]
    crisis_probs: Dict[str, float]
    top_emotion: str
    top_crisis: str
    model_version: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "sentiment_label": self.sentiment_label,
            "sentiment_probs": {
                key: round(float(value), 6)
                for key, value in self.sentiment_probs.items()
            },
            "neg_prob": round(float(self.neg_prob), 6),
            "emotion_probs": {
                key: round(float(value), 6)
                for key, value in self.emotion_probs.items()
            },
            "crisis_probs": {
                key: round(float(value), 6)
                for key, value in self.crisis_probs.items()
            },
            "top_emotion": self.top_emotion,
            "top_crisis": self.top_crisis,
            "model_version": self.model_version,
        }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


class CrisisClassifier:
    """Lazy ONNX wrapper around the Phase-B multi-task model.

    The model is loaded on the first call to :meth:`classify` so importing this
    module stays cheap. Keep one instance per Python worker (see
    :func:`get_classifier`) so the ONNX session and tokenizer are reused across
    Spark micro-batches.
    """

    def __init__(
        self,
        model_dir: Optional[os.PathLike | str] = None,
        *,
        max_len: Optional[int] = None,
        use_calibrators: bool = True,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.requested_max_len = max_len
        self.use_calibrators = use_calibrators
        self.providers = list(providers) if providers else ["CPUExecutionProvider"]

        self._session = None
        self._tokenizer = None
        self._sentiment_calibrators = None
        self._spam_calibrator = None

        self.sentiment_map: Dict[str, str] = dict(DEFAULT_SENTIMENT_MAP)
        self.emotion_types: tuple[str, ...] = DEFAULT_EMOTION_TYPES
        self.crisis_types: tuple[str, ...] = DEFAULT_CRISIS_TYPES
        self.model_version = "phase_b_domain"
        self.max_len = int(max_len) if max_len else DEFAULT_MAX_LEN
        self.word_segmenter: Optional[str] = None
        self._base_checkpoint: str = "vinai/phobert-base-v2"

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_config(self) -> None:
        path = self.model_dir / CONFIG_FILENAME
        if not path.is_file():
            raise ModelNotAvailableError(f"Missing model config: {path}")
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)

        # key -> name (the notebook stores {"0": "negative", ...})
        self.sentiment_map = {
            str(key): str(value)
            for key, value in (config.get("sentiment_map") or DEFAULT_SENTIMENT_MAP).items()
        }
        self.emotion_types = tuple(config.get("emotion_types") or DEFAULT_EMOTION_TYPES)
        self.crisis_types = tuple(config.get("crisis_types") or DEFAULT_CRISIS_TYPES)
        if self.requested_max_len is None:
            self.max_len = int(config.get("max_len") or DEFAULT_MAX_LEN)
        best_f1 = config.get("best_val_avg_f1")
        checkpoint = config.get("base_checkpoint", "vinai/phobert-base-v2")
        self._base_checkpoint = str(checkpoint)
        segmenter = config.get("word_segmenter")
        if segmenter is None and "phobert" in self._base_checkpoint.lower():
            segmenter = "pyvi"
        self.word_segmenter = str(segmenter).lower() if segmenter else None
        self.model_version = (
            f"phase_b_domain/{checkpoint}/avg_f1={float(best_f1):.4f}"
            if isinstance(best_f1, (int, float))
            else f"phase_b_domain/{checkpoint}"
        )

    def _load(self) -> None:
        if self._session is not None:
            return
        if not model_files_present(self.model_dir):
            raise ModelNotAvailableError(
                "Phase-B artifacts not found in "
                f"{self.model_dir}. Expected {ONNX_FILENAME}, {CONFIG_FILENAME} "
                f"and {TOKENIZER_DIRNAME}/tokenizer.json."
            )

        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ModelNotAvailableError(
                "onnxruntime is not installed. Run: pip install onnxruntime"
            ) from exc

        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ModelNotAvailableError(
                "transformers is not installed. Run: pip install transformers"
            ) from exc

        self._load_config()

        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self.model_dir / ONNX_FILENAME),
            sess_options=session_options,
            providers=self.providers,
        )

        # The graph was exported with a fixed sequence length; trust the graph
        # over the config so a re-export never silently breaks batching.
        input_shape = self._session.get_inputs()[0].shape
        if len(input_shape) == 2 and isinstance(input_shape[1], int):
            self.max_len = int(input_shape[1])

        tok_dir = self.model_dir / TOKENIZER_DIRNAME
        use_fast = (tok_dir / "tokenizer.json").is_file() and (
            "phobert" not in self._base_checkpoint.lower()
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(tok_dir),
            use_fast=use_fast,
        )

        if self.use_calibrators:
            self._sentiment_calibrators = self._load_pickle(
                SENTIMENT_CALIBRATOR_FILENAME
            )

        logger.info(
            "Loaded Phase-B classifier %s (max_len=%d, providers=%s)",
            self.model_version,
            self.max_len,
            self._session.get_providers(),
        )

    def _load_pickle(self, filename: str):
        path = self.model_dir / filename
        if not path.is_file():
            return None
        try:
            import joblib
        except ImportError:  # pragma: no cover - optional dependency
            logger.warning("joblib is not installed; skipping %s", filename)
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return joblib.load(path)
        except Exception as exc:  # pragma: no cover - corrupt artifact guard
            logger.warning("Could not load %s (%s); using raw probabilities", filename, exc)
            return None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def close(self) -> None:
        self._session = None
        self._tokenizer = None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _calibrate_sentiment(self, probs: np.ndarray) -> np.ndarray:
        calibrators = self._sentiment_calibrators
        if not calibrators or len(calibrators) != probs.shape[1]:
            return probs
        calibrated = np.column_stack(
            [np.asarray(calibrators[i].predict(probs[:, i]), dtype=np.float64)
             for i in range(probs.shape[1])]
        )
        calibrated = np.clip(calibrated, 0.0, 1.0)
        totals = calibrated.sum(axis=1, keepdims=True)
        # Isotonic one-vs-rest outputs do not have to sum to 1. Renormalise when
        # possible, otherwise keep the raw softmax for that row.
        safe = totals[:, 0] > 0.0
        normalised = np.divide(
            calibrated,
            totals,
            out=probs.copy(),
            where=totals > 0.0,
        )
        normalised[~safe] = probs[~safe]
        return normalised

    def _empty_result(self) -> ClassificationResult:
        sentiment_probs = {name: 0.0 for name in self.sentiment_map.values()}
        neutral = self.sentiment_map.get("1", "neutral")
        sentiment_probs[neutral] = 1.0
        return ClassificationResult(
            sentiment_label=neutral,
            sentiment_probs=sentiment_probs,
            neg_prob=0.0,
            emotion_probs={name: 0.0 for name in self.emotion_types},
            crisis_probs={name: 0.0 for name in self.crisis_types},
            top_emotion="neutral",
            top_crisis="other",
            model_version=self.model_version,
        )

    def _segment_texts(self, texts: Sequence[str]) -> List[str]:
        if self.word_segmenter != "pyvi":
            return list(texts)
        try:
            from pyvi import ViTokenizer
        except ImportError:
            logger.warning("pyvi is not installed; skipping Vietnamese word segmentation")
            return list(texts)
        return [ViTokenizer.tokenize(t) for t in texts]

    def classify(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
    ) -> List[ClassificationResult]:
        """Classify a batch of texts. Blank texts yield a neutral result."""
        if not texts:
            return []
        results: List[Optional[ClassificationResult]] = [None] * len(texts)
        pending: List[int] = []
        cleaned: List[str] = []
        for index, text in enumerate(texts):
            value = "" if text is None else str(text).strip()
            if value:
                pending.append(index)
                cleaned.append(value)

        if not pending:
            # Config is needed for label names, but the ONNX session is not.
            self._load_config()
            return [self._empty_result() for _ in texts]

        self._load()
        assert self._session is not None and self._tokenizer is not None

        cleaned = self._segment_texts(cleaned)

        for start in range(0, len(cleaned), max(1, batch_size)):
            chunk = cleaned[start : start + batch_size]
            encoded = self._tokenizer(
                chunk,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="np",
            )
            input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
            attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
            logits_sentiment, logits_emotion, logits_crisis, *_unused = (
                self._session.run(
                    None,
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )
            )

            sentiment_probs = self._calibrate_sentiment(
                _softmax(np.asarray(logits_sentiment, dtype=np.float64))
            )
            emotion_probs = _sigmoid(np.asarray(logits_emotion, dtype=np.float64))
            crisis_probs = _sigmoid(np.asarray(logits_crisis, dtype=np.float64))

            for offset, index in enumerate(pending[start : start + batch_size]):
                label_index = int(np.argmax(sentiment_probs[offset]))
                label = self.sentiment_map.get(str(label_index), "neutral")
                sentiment_map = {
                    self.sentiment_map.get(str(i), str(i)): float(
                        sentiment_probs[offset][i]
                    )
                    for i in range(len(sentiment_probs[offset]))
                }
                emotions = {
                    name: float(emotion_probs[offset][i])
                    for i, name in enumerate(self.emotion_types)
                    if i < emotion_probs.shape[1]
                }
                crises = {
                    name: float(crisis_probs[offset][i])
                    for i, name in enumerate(self.crisis_types)
                    if i < crisis_probs.shape[1]
                }
                results[index] = ClassificationResult(
                    sentiment_label=label,
                    sentiment_probs=sentiment_map,
                    neg_prob=float(sentiment_map.get("negative", 0.0)),
                    emotion_probs=emotions,
                    crisis_probs=crises,
                    top_emotion=max(emotions, key=emotions.get) if emotions else "neutral",
                    top_crisis=max(crises, key=crises.get) if crises else "other",
                    model_version=self.model_version,
                )

        return [item if item is not None else self._empty_result() for item in results]

    def classify_one(self, text: str) -> ClassificationResult:
        return self.classify([text])[0]


_classifier: Optional[CrisisClassifier] = None


def get_classifier(
    model_dir: Optional[os.PathLike | str] = None,
    **kwargs,
) -> CrisisClassifier:
    """Process-wide singleton, safe to reuse across Spark micro-batches."""
    global _classifier
    directory = Path(model_dir) if model_dir else Path(
        os.getenv("PHASE_B_MODEL_DIR") or DEFAULT_MODEL_DIR
    )
    if _classifier is None or _classifier.model_dir != directory:
        _classifier = CrisisClassifier(directory, **kwargs)
    return _classifier
