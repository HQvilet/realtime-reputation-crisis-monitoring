"""Unit tests for ClassicalCrisisClassifier, EnsembleCrisisClassifier and backend routing."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.processing.crisis_classifier import (
    ClassificationResult,
    ClassicalCrisisClassifier,
    DEFAULT_CRISIS_TYPES,
    DEFAULT_EMOTION_TYPES,
    DEFAULT_SENTIMENT_MAP,
    EnsembleCrisisClassifier,
    ModelNotAvailableError,
    get_classifier,
)


def _write_dummy_baseline(tmp_path, backend: str = "tfidf_lr"):
    texts = [
        "xe cháy nổ nguy hiểm lừa đảo khách hàng",
        "sản phẩm lừa đảo chiếm đoạt tài sản khởi tố",
        "hôm nay trời đẹp thông báo lịch bảo trì",
        "công ty cập nhật chính sách mới",
        "dịch vụ tuyệt vời sản phẩm rất tốt hài lòng",
        "khách hàng khen ngợi chất lượng xuất sắc",
    ]
    y_sent = np.array([0, 0, 1, 1, 2, 2])
    y_emo = np.zeros((6, len(DEFAULT_EMOTION_TYPES)), dtype=int)
    y_emo[0, 0] = 1  # anger
    y_emo[1, 0] = 1
    y_emo[2, 6] = 1  # neutral
    y_emo[3, 6] = 1
    y_emo[4, 4] = 1  # joy
    y_emo[5, 4] = 1

    y_cr = np.zeros((6, len(DEFAULT_CRISIS_TYPES)), dtype=int)
    y_cr[0, 0] = 1  # product_safety
    y_cr[1, 1] = 1  # fraud

    vec = TfidfVectorizer()
    X = vec.fit_transform(texts)
    sent_model = LogisticRegression(max_iter=200).fit(X, y_sent)
    emo_model = OneVsRestClassifier(LogisticRegression(max_iter=200)).fit(X, y_emo)
    cr_model = OneVsRestClassifier(LogisticRegression(max_iter=200)).fit(X, y_cr)

    artifact = {
        "backend": backend,
        "vectorizer": vec,
        "sentiment_model": sent_model,
        "emotion_model": emo_model,
        "crisis_model": cr_model,
        "sentiment_map": {str(k): v for k, v in DEFAULT_SENTIMENT_MAP.items()},
        "emotion_types": list(DEFAULT_EMOTION_TYPES),
        "crisis_types": list(DEFAULT_CRISIS_TYPES),
    }
    joblib.dump(artifact, tmp_path / f"{backend}.joblib")


class _StubPhobert:
    def __init__(self):
        self.model_dir = None
        self.is_loaded = True

    def close(self):
        pass

    def classify(self, texts, *, batch_size=16):
        return [
            ClassificationResult(
                sentiment_label="negative",
                sentiment_probs={"negative": 0.9, "neutral": 0.05, "positive": 0.05},
                neg_prob=0.9,
                emotion_probs={e: (0.8 if e == "anger" else 0.1) for e in DEFAULT_EMOTION_TYPES},
                crisis_probs={c: (0.85 if c == "fraud" else 0.05) for c in DEFAULT_CRISIS_TYPES},
                top_emotion="anger",
                top_crisis="fraud",
                model_version="stub_phobert",
            )
            for _ in texts
        ]


def test_classical_missing_artifact_raises(tmp_path):
    clf = ClassicalCrisisClassifier("tfidf_lr", tmp_path)
    with pytest.raises(ModelNotAvailableError):
        clf.classify_one("bài viết thử nghiệm")


def test_classical_classify_returns_all_three_heads(tmp_path):
    _write_dummy_baseline(tmp_path, "tfidf_lr")
    clf = ClassicalCrisisClassifier("tfidf_lr", tmp_path)
    res = clf.classify_one("sản phẩm lừa đảo chiếm đoạt tài sản")
    assert res.sentiment_label in {"negative", "neutral", "positive"}
    assert abs(sum(res.sentiment_probs.values()) - 1.0) < 1e-6
    assert set(res.emotion_probs.keys()) == set(DEFAULT_EMOTION_TYPES)
    assert set(res.crisis_probs.keys()) == set(DEFAULT_CRISIS_TYPES)
    assert res.model_version == "baseline/tfidf_lr"


def test_classical_blank_text_returns_neutral_without_loading(tmp_path):
    clf = ClassicalCrisisClassifier("tfidf_lr", tmp_path)
    res = clf.classify_one("   ")
    assert not clf.is_loaded
    assert res.sentiment_label == "neutral"
    assert res.neg_prob == 0.0


def test_ensemble_blends_probabilities_and_normalizes(tmp_path):
    _write_dummy_baseline(tmp_path, "tfidf_lr")
    cl = ClassicalCrisisClassifier("tfidf_lr", tmp_path)
    ens = EnsembleCrisisClassifier(phobert=_StubPhobert(), classical=cl, phobert_weight=0.7)
    res = ens.classify_one("sản phẩm lừa đảo chiếm đoạt tài sản")
    assert abs(sum(res.sentiment_probs.values()) - 1.0) < 1e-6
    assert res.crisis_probs["fraud"] > 0.5
    assert "ensemble(phobert=0.70,tfidf_lr=0.30)" == res.model_version


def test_get_classifier_routes_by_backend(tmp_path, monkeypatch):
    _write_dummy_baseline(tmp_path, "tfidf_svm")
    monkeypatch.setenv("CLASSIFIER_BACKEND", "tfidf_svm")
    monkeypatch.setenv("BASELINE_MODEL_DIR", str(tmp_path))
    clf = get_classifier()
    assert isinstance(clf, ClassicalCrisisClassifier)
    assert clf.backend == "tfidf_svm"

    with pytest.raises(ValueError):
        get_classifier(backend="unknown_backend")
