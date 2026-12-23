"""Inter-Annotator Agreement (Cohen's / Fleiss' Kappa) & blind-sample exporter.

Supports the full Section 5 consensus workflow:
  1. Export a stratified blind sample (without AI labels) for independent
     human annotation:
       python scripts/compute_iaa_kappa.py --export-blind-sample --sample-size 200
  2. Compute per-label Cohen's kappa (2 annotators) or Fleiss' kappa (3+
     annotators), generate an adjudication CSV for disagreements, and save a
     versioned Markdown/JSON report:
       python scripts/compute_iaa_kappa.py \\
           --files data/annotations/annotator_A.csv data/annotations/annotator_B.csv \\
           --guideline v1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.crisis_classifier import DEFAULT_CRISIS_TYPES, DEFAULT_EMOTION_TYPES

DEFAULT_SOURCE_DATA = REPO_ROOT / "data" / "training" / "bkai_labeled_final.jsonl"
DEFAULT_ANNOTATIONS_DIR = REPO_ROOT / "data" / "annotations"

SENTIMENT_LABELS = ("negative", "neutral", "positive")
EMOTION_LABELS = tuple(DEFAULT_EMOTION_TYPES)
CRISIS_LABELS = tuple(DEFAULT_CRISIS_TYPES)


def _split_multi_label(raw: str) -> List[str]:
    if not raw or not str(raw).strip():
        return []
    return [
        part.strip().lower()
        for part in str(raw).replace(";", "|").replace(",", "|").split("|")
        if part.strip()
    ]


def compute_fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """Compute Fleiss' kappa for an (N_items, K_categories) count matrix."""
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return 0.0
    n_items, _ = mat.shape
    n_raters = float(mat[0].sum())
    if n_raters <= 1.0:
        return 0.0

    p_j = mat.sum(axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j ** 2))
    p_i = (np.sum(mat ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_i))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def compute_binary_kappa(
    raters_vectors: Sequence[Sequence[int]],
) -> float:
    """Compute Cohen's kappa (2 raters) or Fleiss' kappa (3+ raters) for binary labels."""
    n_raters = len(raters_vectors)
    if n_raters < 2 or not raters_vectors[0]:
        return 0.0
    if n_raters == 2:
        a = np.asarray(raters_vectors[0], dtype=int)
        b = np.asarray(raters_vectors[1], dtype=int)
        if np.array_equal(a, b):
            return 1.0
        val = cohen_kappa_score(a, b)
        return 0.0 if np.isnan(val) else float(val)

    n_items = len(raters_vectors[0])
    mat = np.zeros((n_items, 2), dtype=np.float64)
    for vec in raters_vectors:
        for i, val in enumerate(vec):
            mat[i, 1 if int(val) else 0] += 1.0
    return compute_fleiss_kappa(mat)


def compute_multiclass_kappa(
    raters_labels: Sequence[Sequence[str]],
    categories: Sequence[str],
) -> float:
    """Compute Cohen's kappa (2 raters) or Fleiss' kappa (3+ raters) for single-label task."""
    n_raters = len(raters_labels)
    if n_raters < 2 or not raters_labels[0]:
        return 0.0
    if n_raters == 2:
        a = list(raters_labels[0])
        b = list(raters_labels[1])
        if a == b:
            return 1.0
        val = cohen_kappa_score(a, b, labels=list(categories))
        return 0.0 if np.isnan(val) else float(val)

    cat_to_idx = {c: idx for idx, c in enumerate(categories)}
    n_items = len(raters_labels[0])
    mat = np.zeros((n_items, len(categories)), dtype=np.float64)
    for vec in raters_labels:
        for i, label in enumerate(vec):
            if label in cat_to_idx:
                mat[i, cat_to_idx[label]] += 1.0
    return compute_fleiss_kappa(mat)


def _kappa_status(kappa: float) -> str:
    if kappa >= 0.80:
        return "CAO (>=0.80)"
    if kappa >= 0.60:
        return "CHAP NHAN (0.60-0.79)"
    return "CAN SUA GUIDELINE (<0.60)"


def export_blind_sample(
    source_path: Path,
    out_dir: Path,
    *,
    sample_size: int = 200,
    seed: int = 42,
) -> Tuple[Path, Path, Path]:
    """Export stratified unlabeled samples for independent human annotation."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source dataset not found: {source_path}")

    by_stratum: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    seen = set()
    with source_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = str(rec.get("post_id") or f"sample_{idx:05d}")
            if pid in seen:
                continue
            seen.add(pid)
            title = str(rec.get("title") or "").strip()
            body = str(rec.get("text") or "").strip()
            text = " ".join(p for p in (title, body) if p)
            if not text:
                continue
            sent = str(rec.get("sentiment") or "neutral").lower().strip()
            crises = rec.get("crisis_type") or rec.get("crisis_types") or []
            primary_crisis = str(crises[0].get("type") if isinstance(crises[0], dict) else crises[0]) if crises else "none"
            by_stratum[f"{sent}|{primary_crisis}"].append(
                {
                    "sample_id": pid,
                    "platform": str(rec.get("platform") or ""),
                    "text": text,
                }
            )

    rng = np.random.default_rng(seed)
    all_strata = sorted(by_stratum.keys())
    total_available = sum(len(v) for v in by_stratum.values())
    target = min(sample_size, total_available)

    selected: List[Dict[str, str]] = []
    for stratum in all_strata:
        items = by_stratum[stratum]
        quota = max(1, round(target * len(items) / total_available))
        chosen_idx = rng.choice(len(items), size=min(quota, len(items)), replace=False)
        for ci in chosen_idx:
            selected.append(items[int(ci)])

    rng.shuffle(selected)
    selected = selected[:target]

    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / "blind_samples.csv"
    with blind_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "platform", "text"])
        writer.writeheader()
        writer.writerows(selected)

    def _write_annotator_template(name: str) -> Path:
        path = out_dir / f"annotator_{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_id",
                    "annotator",
                    "sentiment",
                    "emotion",
                    "crisis_type",
                    "annotated_at",
                ],
            )
            writer.writeheader()
            for row in selected:
                writer.writerow(
                    {
                        "sample_id": row["sample_id"],
                        "annotator": name,
                        "sentiment": "",
                        "emotion": "",
                        "crisis_type": "",
                        "annotated_at": "",
                    }
                )
        return path

    path_a = _write_annotator_template("A")
    path_b = _write_annotator_template("B")
    return blind_path, path_a, path_b


def load_annotator_csv(path: Path) -> Dict[str, Dict[str, object]]:
    rows: Dict[str, Dict[str, object]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sid = str(r.get("sample_id") or "").strip()
            if not sid:
                continue
            rows[sid] = {
                "annotator": str(r.get("annotator") or path.stem).strip(),
                "sentiment": str(r.get("sentiment") or "").strip().lower(),
                "emotion": set(_split_multi_label(str(r.get("emotion") or ""))),
                "crisis_type": set(_split_multi_label(str(r.get("crisis_type") or ""))),
                "annotated_at": str(r.get("annotated_at") or "").strip(),
            }
    return rows


def evaluate_agreement(
    annotator_files: Sequence[Path],
    *,
    guideline_version: str = "v1",
    out_dir: Path = DEFAULT_ANNOTATIONS_DIR,
) -> Dict[str, object]:
    """Compute Cohen's/Fleiss' kappa per label and export adjudication + report."""
    loaded = [load_annotator_csv(p) for p in annotator_files]
    common_ids = sorted(set.intersection(*(set(d.keys()) for d in loaded)))
    # Filter to rows where all annotators filled sentiment
    valid_ids = [
        sid for sid in common_ids if all(d[sid]["sentiment"] in SENTIMENT_LABELS for d in loaded)
    ]
    if not valid_ids:
        raise ValueError("No common annotated rows with valid sentiment labels found.")

    method = "Cohen's kappa" if len(loaded) == 2 else "Fleiss' kappa"
    results: List[Dict[str, object]] = []

    # 1. Sentiment (overall + per-class)
    sent_seqs = [[str(d[sid]["sentiment"]) for sid in valid_ids] for d in loaded]
    overall_sent_k = compute_multiclass_kappa(sent_seqs, SENTIMENT_LABELS)
    results.append(
        {
            "task": "sentiment",
            "label": "ALL_SENTIMENT",
            "kappa": round(overall_sent_k, 4),
            "status": _kappa_status(overall_sent_k),
        }
    )
    for label in SENTIMENT_LABELS:
        bin_vecs = [[1 if d[sid]["sentiment"] == label else 0 for sid in valid_ids] for d in loaded]
        k = compute_binary_kappa(bin_vecs)
        results.append(
            {"task": "sentiment", "label": label, "kappa": round(k, 4), "status": _kappa_status(k)}
        )

    # 2. Emotion (per-label binary)
    for label in EMOTION_LABELS:
        bin_vecs = [[1 if label in d[sid]["emotion"] else 0 for sid in valid_ids] for d in loaded]
        k = compute_binary_kappa(bin_vecs)
        results.append(
            {"task": "emotion", "label": label, "kappa": round(k, 4), "status": _kappa_status(k)}
        )

    # 3. Crisis type (per-label binary)
    for label in CRISIS_LABELS:
        bin_vecs = [[1 if label in d[sid]["crisis_type"] else 0 for sid in valid_ids] for d in loaded]
        k = compute_binary_kappa(bin_vecs)
        results.append(
            {"task": "crisis_type", "label": label, "kappa": round(k, 4), "status": _kappa_status(k)}
        )

    # 4. Build adjudication file for disagreements
    out_dir.mkdir(parents=True, exist_ok=True)
    adj_path = out_dir / f"adjudication_{guideline_version}.csv"
    disagreements = 0
    with adj_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["sample_id", "label_A", "label_B", "final_label", "reason"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sid in valid_ids:
            sigs = [
                f"s={d[sid]['sentiment']};e={'|'.join(sorted(d[sid]['emotion']))};c={'|'.join(sorted(d[sid]['crisis_type']))}"
                for d in loaded
            ]
            if len(set(sigs)) > 1:
                disagreements += 1
                writer.writerow(
                    {
                        "sample_id": sid,
                        "label_A": sigs[0],
                        "label_B": sigs[1] if len(sigs) > 1 else "",
                        "final_label": "",
                        "reason": "",
                    }
                )

    report = {
        "guideline_version": guideline_version,
        "method": method,
        "num_annotators": len(loaded),
        "num_samples": len(valid_ids),
        "disagreements": disagreements,
        "adjudication_file": str(adj_path),
        "results": results,
    }

    json_path = out_dir / f"iaa_report_{guideline_version}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Báo cáo Đồng thuận Gán nhãn ({method})",
        f"- **Phiên bản Guideline**: `{guideline_version}`",
        f"- **Số người gán**: `{len(loaded)}` | **Số mẫu hợp lệ**: `{len(valid_ids)}` | **Số ca cần phân xử**: `{disagreements}`",
        "",
        "| Nhóm | Nhãn | Kappa | Đánh giá |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for r in results:
        md_lines.append(f"| {r['task']} | `{r['label']}` | {r['kappa']:.4f} | {r['status']} |")
    md_path = out_dir / f"iaa_report_{guideline_version}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute Cohen's/Fleiss' Kappa and export blind samples.")
    parser.add_argument("--export-blind-sample", action="store_true", help="Export blind CSV + annotator templates.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_DATA, help="Source labeled JSONL.")
    parser.add_argument("--sample-size", type=int, default=200, help="Number of samples for blind export.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--files", nargs="+", type=Path, help="Annotator CSV files to evaluate.")
    parser.add_argument("--guideline", default="v1", help="Guideline version tag (e.g. v1, v2).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.export_blind_sample:
        blind, a, b = export_blind_sample(
            args.source, args.out_dir, sample_size=args.sample_size, seed=args.seed
        )
        print(f"Exported blind samples -> {blind}")
        print(f"Created annotator templates -> {a}, {b}")
        return 0

    if args.files:
        report = evaluate_agreement(args.files, guideline_version=args.guideline, out_dir=args.out_dir)
        print(
            f"=== {report['method']} (guideline={report['guideline_version']}, "
            f"n={report['num_samples']}, disagreements={report['disagreements']}) ==="
        )
        for r in report["results"]:
            print(f"  {r['task']:<12s} | {r['label']:<18s} | {r['kappa']:>6.4f} | {r['status']}")
        return 0

    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
