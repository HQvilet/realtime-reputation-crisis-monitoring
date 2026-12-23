"""Unit tests for Cohen's / Fleiss' Kappa and adjudication report generation."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.compute_iaa_kappa import (
    compute_binary_kappa,
    compute_fleiss_kappa,
    compute_multiclass_kappa,
    evaluate_agreement,
)


def test_cohen_and_fleiss_kappa_calculations():
    # Perfect agreement for 2 raters
    assert compute_binary_kappa([[1, 0, 1, 0], [1, 0, 1, 0]]) == pytest.approx(1.0)
    # Perfect agreement for 3 raters (Fleiss)
    assert compute_binary_kappa([[1, 0, 1, 0], [1, 0, 1, 0], [1, 0, 1, 0]]) == pytest.approx(1.0)
    # Multiclass 3 raters
    assert compute_multiclass_kappa(
        [
            ["negative", "neutral", "positive", "negative"],
            ["negative", "neutral", "positive", "negative"],
            ["negative", "neutral", "positive", "negative"],
        ],
        ("negative", "neutral", "positive"),
    ) == pytest.approx(1.0)
    # Fleiss matrix with partial agreement
    k = compute_fleiss_kappa([[3, 0], [0, 3], [2, 1], [1, 2]])
    assert 0.0 < k < 1.0


def test_evaluate_agreement_writes_adjudication_and_reports(tmp_path: Path):
    a_path = tmp_path / "annotator_A.csv"
    b_path = tmp_path / "annotator_B.csv"
    rows_a = [
        ("s1", "A", "negative", "anger", "legal", "2026-12-23"),
        ("s2", "A", "neutral", "neutral", "", "2026-12-23"),
        ("s3", "A", "negative", "fear", "fraud", "2026-12-23"),
        ("s4", "A", "positive", "joy", "", "2026-12-23"),
    ]
    rows_b = [
        ("s1", "B", "negative", "anger", "legal", "2026-12-23"),
        ("s2", "B", "neutral", "neutral", "", "2026-12-23"),
        ("s3", "B", "negative", "anger", "fraud|pricing", "2026-12-23"),
        ("s4", "B", "positive", "joy", "", "2026-12-23"),
    ]
    for path, rows in ((a_path, rows_a), (b_path, rows_b)):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "annotator", "sentiment", "emotion", "crisis_type", "annotated_at"])
            w.writerows(rows)

    report = evaluate_agreement([a_path, b_path], guideline_version="v1", out_dir=tmp_path)
    assert report["method"] == "Cohen's kappa"
    assert report["num_samples"] == 4
    assert report["disagreements"] == 1
    assert (tmp_path / "adjudication_v1.csv").is_file()
    assert (tmp_path / "iaa_report_v1.md").is_file()
    assert (tmp_path / "iaa_report_v1.json").is_file()
