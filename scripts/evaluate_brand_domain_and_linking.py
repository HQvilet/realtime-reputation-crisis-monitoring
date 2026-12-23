"""Export and evaluate the real Facebook brand-domain test set (Priority 2).

Addresses two reviewer requirements in one unified workflow:
  - 3.2 Domain Shift: Evaluate all 5 NLP models (TF-IDF LR / SVM / LightGBM,
    PhoBERT ONNX int8, Ensemble) on 340 real Vietnamese Facebook brand posts
    and report the exact F1 drop compared to BKAI news validation (N = 772).
  - 3.3 Entity Linking Precision / Recall: Evaluate EntityLinker (both
    NER=false and NER=true) against human ground-truth ``true_brands`` on
    >= 200 real posts.

Usage:
  1. Export blank annotation template:
       python scripts/evaluate_brand_domain_and_linking.py --export-template
  2. Fill ``true_brands``, ``true_sentiment``, ``true_emotion``, ``true_crisis_type``
     in Excel and save as ``data/evaluation/brand_domain_test_340_done.csv``.
  3. Run automated evaluation:
       python scripts/evaluate_brand_domain_and_linking.py --evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.brand_registry import BrandRegistry
from src.processing.crisis_classifier import (
    ClassicalCrisisClassifier,
    CrisisClassifier,
    DEFAULT_CRISIS_TYPES,
    DEFAULT_EMOTION_TYPES,
    DEFAULT_SENTIMENT_MAP,
    EnsembleCrisisClassifier,
    model_files_present,
)
from src.processing.entity_linker import MultilingualEntityLinker

RAW_FB_PATH = REPO_ROOT / "data" / "raw" / "archive" / "facebook-brand-search_2026-12-17.jsonl"
REGISTRY_PATH = REPO_ROOT / "notebooks" / "brand_registry.jsonl"
BKAI_BENCH_PATH = REPO_ROOT / "models" / "baselines" / "benchmark_results.json"

EVAL_DIR = REPO_ROOT / "data" / "evaluation"
TEMPLATE_CSV = EVAL_DIR / "brand_domain_test_340.csv"
DONE_CSV = EVAL_DIR / "brand_domain_test_340_done.csv"
RESULTS_JSON = EVAL_DIR / "brand_domain_and_linking_results.json"

SENTIMENT_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
EMOTION_TYPES = list(DEFAULT_EMOTION_TYPES)
CRISIS_TYPES = list(DEFAULT_CRISIS_TYPES)
EMOTION_TO_ID = {n: i for i, n in enumerate(EMOTION_TYPES)}
CRISIS_TO_ID = {n: i for i, n in enumerate(CRISIS_TYPES)}


def export_template(raw_path: Path = RAW_FB_PATH, out_csv: Path = TEMPLATE_CSV) -> None:
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw Facebook archive: {raw_path}")

    rows: List[Dict[str, str]] = []
    seen: Set[str] = set()
    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            text = str(rec.get("text") or "").strip()
            pid = str(rec.get("post_id") or "")
            if not text or not pid or pid in seen:
                continue
            seen.add(pid)
            rows.append({
                "post_id": pid,
                "platform": str(rec.get("platform") or "facebook"),
                "url": str(rec.get("url") or ""),
                "text": text,
                # 4 cột trống để nhóm tự gán đáp án thật (ground truth)
                "true_brands": "",       # vd: vinfast, shopee (hoặc "NONE" nếu không nhắc hãng nào trong registry)
                "true_sentiment": "",    # negative | neutral | positive
                "true_emotion": "",      # vd: anger, sadness (cách nhau dấu phẩy)
                "true_crisis_type": "",  # vd: product_quality, customer_service (để trống nếu không có khủng hoảng)
            })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Đã xuất {len(df)} bài viết Facebook thật (duy nhất) ra: {out_csv}")

    if REGISTRY_PATH.is_file():
        brand_ids = [json.loads(l)["brand_id"] for l in REGISTRY_PATH.open(encoding="utf-8") if l.strip()]
        print(f"Danh sách brand_id hợp lệ ({len(brand_ids)} hãng): {', '.join(brand_ids)}")
    print(
        "\nHướng dẫn gán nhãn nhanh:\n"
        "  - Cột true_brands: điền brand_id (cách nhau dấu phẩy), điền NONE nếu bài không nhắc hãng nào thuộc registry.\n"
        "    (Gán tối thiểu 200 dòng đầu cho 3.3, hoặc cả 340 dòng).\n"
        "  - Cột true_sentiment / true_emotion / true_crisis_type: gán cho 300-340 dòng để đo Domain Shift (3.2).\n"
        f"  - Lưu file đã chấm thành: {DONE_CSV}\n"
        "  - Chạy chấm tự động: python scripts/evaluate_brand_domain_and_linking.py --evaluate"
    )


def _parse_set(val) -> Set[str]:
    if pd.isna(val):
        return set()
    raw = str(val).strip()
    if not raw or raw.upper() == "NONE":
        return set()
    return {item.strip().lower() for item in raw.split(",") if item.strip() and item.strip().upper() != "NONE"}


def _load_registry() -> BrandRegistry:
    rows = [json.loads(l) for l in REGISTRY_PATH.open(encoding="utf-8") if l.strip()]
    return BrandRegistry.load_from_rows(rows)


def evaluate_entity_linking(df: pd.DataFrame, use_ner: bool, disambiguation_mode: str = "semantic") -> Dict[str, object]:
    # Chỉ đánh giá các dòng đã có gán đáp án true_brands (bao gồm cả giá trị "NONE")
    labeled = df[df["true_brands"].notna() & (df["true_brands"].astype(str).str.strip() != "")].copy()
    if labeled.empty:
        return {"evaluated_samples": 0}

    registry = _load_registry()
    linker = MultilingualEntityLinker(
        registry=registry,
        use_ner=use_ner,
        disambiguation_mode=disambiguation_mode,
    )

    tp = fp = fn = exact_matches = 0
    for _, row in labeled.iterrows():
        gold = _parse_set(row["true_brands"])
        post = {
            "post_id": str(row["post_id"]),
            "text": str(row["text"]),
            "url": str(row.get("url") or ""),
        }
        res = linker.link_entities(post)
        pred = set(res.auto_linked_brands)
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if gold == pred:
            exact_matches += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ner_tag = "NER=true" if use_ner else "NER=false"
    return {
        "mode": f"{disambiguation_mode} ({ner_tag})",
        "evaluated_samples": int(len(labeled)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_match_acc": round(exact_matches / len(labeled), 4),
    }


def evaluate_nlp_domain_shift(df: pd.DataFrame) -> List[Dict[str, object]]:
    labeled = df[df["true_sentiment"].notna() & (df["true_sentiment"].astype(str).str.strip() != "")].copy()
    if labeled.empty:
        return []

    texts = labeled["text"].astype(str).tolist()
    y_sent = np.array([SENTIMENT_TO_ID[str(v).strip().lower()] for v in labeled["true_sentiment"]], dtype=np.int64)
    y_emo = np.zeros((len(labeled), len(EMOTION_TYPES)), dtype=np.int64)
    y_cr = np.zeros((len(labeled), len(CRISIS_TYPES)), dtype=np.int64)

    for idx, (_, row) in enumerate(labeled.iterrows()):
        emos = _parse_set(row.get("true_emotion", ""))
        for e in emos:
            if e in EMOTION_TO_ID:
                y_emo[idx, EMOTION_TO_ID[e]] = 1
        if y_emo[idx].sum() == 0:
            y_emo[idx, EMOTION_TO_ID["neutral"]] = 1

        crs = _parse_set(row.get("true_crisis_type", ""))
        for c in crs:
            if c in CRISIS_TO_ID:
                y_cr[idx, CRISIS_TO_ID[c]] = 1

    # Load BKAI validation reference scores for Delta calculation
    bkai_ref: Dict[str, Dict] = {}
    if BKAI_BENCH_PATH.is_file():
        bdata = json.loads(BKAI_BENCH_PATH.read_text(encoding="utf-8"))
        for m in bdata.get("models", []):
            bkai_ref[m["model"]] = m

    models_to_run: List[Tuple[str, object, float]] = [
        ("TF-IDF + LogisticRegression", ClassicalCrisisClassifier("tfidf_lr"), 0.35),
        ("TF-IDF + LinearSVC (SVM)", ClassicalCrisisClassifier("tfidf_svm"), 0.25),
        ("TF-IDF + LightGBM", ClassicalCrisisClassifier("tfidf_lgbm"), 0.30),
    ]
    if model_files_present():
        pb = CrisisClassifier()
        models_to_run.append(("PhoBERT-base-v2 ONNX int8", pb, 0.30))
        models_to_run.append((
            "Ensemble (PhoBERT 0.5 + tfidf_lr 0.5)",
            EnsembleCrisisClassifier(phobert=pb, classical=ClassicalCrisisClassifier("tfidf_lr"), phobert_weight=0.50),
            0.45,
        ))

    rows: List[Dict[str, object]] = []
    for name, clf, cr_thr in models_to_run:
        preds = clf.classify(texts, batch_size=16)
        p_sent = np.array([SENTIMENT_TO_ID.get(r.sentiment_label, 1) for r in preds], dtype=np.int64)
        p_emo = np.array([[int(r.emotion_probs.get(lbl, 0.0) >= 0.5) for lbl in EMOTION_TYPES] for r in preds], dtype=np.int64)
        p_cr = np.array([[int(r.crisis_probs.get(lbl, 0.0) >= cr_thr) for lbl in CRISIS_TYPES] for r in preds], dtype=np.int64)

        f1_s = float(f1_score(y_sent, p_sent, average="macro", zero_division=0))
        f1_e = float(f1_score(y_emo, p_emo, average="macro", zero_division=0))
        f1_c = float(f1_score(y_cr, p_cr, average="macro", zero_division=0))
        avg_f1 = (f1_s + f1_e + f1_c) / 3.0

        ref = bkai_ref.get(name)
        delta_avg = round(avg_f1 - ref["avg_f1"], 4) if ref else None
        delta_cr = round(f1_c - ref["f1_crisis_macro"], 4) if ref else None

        rows.append({
            "model": name,
            "n_samples": len(texts),
            "brand_f1_sentiment": round(f1_s, 4),
            "brand_f1_emotion": round(f1_e, 4),
            "brand_f1_crisis": round(f1_c, 4),
            "brand_avg_f1": round(avg_f1, 4),
            "bkai_val_avg_f1": ref["avg_f1"] if ref else None,
            "delta_avg_f1": delta_avg,
            "delta_crisis_f1": delta_cr,
        })
    return rows


def run_evaluation(input_csv: Path = DONE_CSV, include_ner: bool = True) -> None:
    if not input_csv.is_file():
        raise FileNotFoundError(
            f"Chưa tìm thấy file đã gán nhãn: {input_csv}\n"
            f"Hãy điền đáp án vào {TEMPLATE_CSV} rồi lưu thành {DONE_CSV}."
        )
    df = pd.read_csv(input_csv, encoding="utf-8-sig")

    print("\n=== 1. ĐÁNH GIÁ ENTITY LINKING (Góp ý 3.3: Heuristic vs Semantic TF-IDF) ===")
    el_results = [
        evaluate_entity_linking(df, use_ner=False, disambiguation_mode="heuristic"),
        evaluate_entity_linking(df, use_ner=False, disambiguation_mode="semantic"),
    ]
    if include_ner:
        el_results.append(evaluate_entity_linking(df, use_ner=True, disambiguation_mode="semantic"))
    for r in el_results:
        if r.get("evaluated_samples", 0) == 0:
            print("  Chưa có dòng nào được điền cột true_brands.")
            break
        print(
            f"  {r['mode']:<38} | N={r['evaluated_samples']} | "
            f"P={r['precision']:.4f} | R={r['recall']:.4f} | F1={r['f1']:.4f} | Exact={r['exact_match_acc']:.4f}"
        )

    print("\n=== 2. ĐÁNH GIÁ DOMAIN SHIFT — TẬP TEST THƯƠNG HIỆU (Góp ý 3.2) ===")
    nlp_results = evaluate_nlp_domain_shift(df)
    if not nlp_results:
        print("  Chưa có dòng nào được điền cột true_sentiment.")
    else:
        print(f"{'Model':<42} | {'Brand Avg':>9} | {'BKAI Val':>8} | {'Delta':>7} | {'Brand Cris':>10}")
        print("-" * 88)
        for r in nlp_results:
            bv = f"{r['bkai_val_avg_f1']:.4f}" if r["bkai_val_avg_f1"] is not None else "N/A"
            dl = f"{r['delta_avg_f1']:+.4f}" if r["delta_avg_f1"] is not None else "N/A"
            print(f"{r['model']:<42} | {r['brand_avg_f1']:>9.4f} | {bv:>8} | {dl:>7} | {r['brand_f1_crisis']:>10.4f}")

    payload = {
        "input_csv": str(input_csv.relative_to(REPO_ROOT)),
        "entity_linking": el_results,
        "nlp_domain_shift": nlp_results,
    }
    RESULTS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu kết quả chi tiết tại: {RESULTS_JSON}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-template", action="store_true", help="Export 340 real Facebook posts to CSV template.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate completed ground-truth CSV.")
    parser.add_argument("--input", type=Path, default=DONE_CSV, help="Path to completed ground-truth CSV.")
    parser.add_argument("--no-ner", action="store_true", help="Skip NER=true Entity Linking pass.")
    args = parser.parse_args()

    if args.export_template:
        export_template()
    elif args.evaluate:
        run_evaluation(args.input, include_ner=not args.no_ner)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
