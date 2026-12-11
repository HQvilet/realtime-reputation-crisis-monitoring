"""Unit/integration tests for the Phase-B ONNX classifier.

The real-model tests are skipped automatically when ``models/phase_b_domain``
is not present (e.g. a stripped CI checkout).
"""

from __future__ import annotations

import math

import pytest

from src.processing.crisis_classifier import (
    CrisisClassifier,
    ModelNotAvailableError,
    model_files_present,
)

MODEL_AVAILABLE = model_files_present()

pytestmark = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="Phase-B ONNX artifacts are not available",
)


@pytest.fixture(scope="module")
def classifier() -> CrisisClassifier:
    return CrisisClassifier()


def test_missing_directory_raises_clear_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="Phase-B artifacts not found"):
        CrisisClassifier(tmp_path).classify(["hello"])


def test_classify_returns_all_four_heads(classifier):
    results = classifier.classify(
        [
            "VinFast thu hồi 6.000 xe điện tại Việt Nam do lỗi pin.",
            "Khuyến mãi lớn cuối năm, giảm giá sốc toàn bộ sản phẩm!",
        ]
    )
    assert len(results) == 2
    negative, promo = results

    assert negative.sentiment_label == "negative"
    assert negative.neg_prob > 0.5
    assert negative.crisis_probs.keys() == set(classifier.crisis_types)
    assert negative.emotion_probs.keys() == set(classifier.emotion_types)
    assert 0.0 <= negative.spam_prob <= 1.0
    assert math.isclose(sum(negative.sentiment_probs.values()), 1.0, rel_tol=1e-4)

    assert promo.sentiment_label == "positive"
    assert promo.spam_prob > negative.spam_prob


def test_blank_text_is_neutral_without_calling_the_model(classifier):
    result = classifier.classify_one("   ")
    assert result.sentiment_label == "neutral"
    assert result.neg_prob == 0.0
    assert result.sentiment_probs["neutral"] == 1.0
    assert set(result.crisis_probs.values()) == {0.0}


def test_config_metadata_is_loaded(classifier):
    assert classifier.model_version.startswith("phase_b_domain/")
    assert classifier.max_len == 256
    assert len(classifier.crisis_types) == 12
    assert len(classifier.emotion_types) == 7
