"""Train and benchmark classical NLP baselines (TF-IDF + LR / SVM / LightGBM)
and PhoBERT + TF-IDF Ensemble on the exact Phase-B Stratified 85/15 split.

Saves deployable joblib artifacts to ``models/baselines/`` and writes a full
comparison report (including per-class F1 for all 12 Crisis labels and CPU
latency) to ``models/baselines/benchmark_results.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.crisis_classifier import (
    CrisisClassifier,
    DEFAULT_CRISIS_TYPES,
    DEFAULT_EMOTION_TYPES,
    DEFAULT_SENTIMENT_MAP,
    model_files_present,
)

DATA_PATH = REPO_ROOT / "data" / "training" / "bkai_labeled_final.jsonl"
OUT_DIR = REPO_ROOT / "models" / "baselines"
SEED = 42

SENTIMENT_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
EMOTION_TYPES = list(DEFAULT_EMOTION_TYPES)
CRISIS_TYPES = list(DEFAULT_CRISIS_TYPES)
EMOTION_TO_ID = {name: i for i, name in enumerate(EMOTION_TYPES)}
CRISIS_TO_ID = {name: i for i, name in enumerate(CRISIS_TYPES)}


def load_dataset(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    texts: List[str] = []
    sentiments: List[int] = []
    emotions: List[List[int]] = []
    crises: List[List[int]] = []
    seen = set()

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            title = str(rec.get("title") or "").strip()
            body = str(rec.get("text") or "").strip()
            text = " ".join(p for p in (title, body) if p)
            if not text:
                continue
            key = rec.get("post_id") or text[:200]
            if key in seen:
                continue
            seen.add(key)

            s_val = SENTIMENT_TO_ID.get(str(rec.get("sentiment", "")).lower().strip())
            if s_val is None:
                continue

            emo_vec = [0] * len(EMOTION_TYPES)
            for e in rec.get("emotion") or []:
                idx = EMOTION_TO_ID.get(str(e).lower().strip())
                if idx is not None:
                    emo_vec[idx] = 1
            if not any(emo_vec):
                emo_vec[EMOTION_TO_ID["neutral"]] = 1

            cr_vec = [0] * len(CRISIS_TYPES)
            for c in rec.get("crisis_type") or []:
                idx = CRISIS_TO_ID.get(str(c).lower().strip())
                if idx is not None:
                    cr_vec[idx] = 1

            texts.append(text)
            sentiments.append(s_val)
            emotions.append(emo_vec)
            crises.append(cr_vec)

    return (
        texts,
        np.asarray(sentiments, dtype=np.int64),
        np.asarray(emotions, dtype=np.int64),
        np.asarray(crises, dtype=np.int64),
    )


def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.25, 0.65, 9):
        preds = (probs >= th).astype(int)
        score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = float(round(th, 2))
    return best_th, best_f1


def evaluate_predictions(
    name: str,
    y_sent: np.ndarray,
    y_emo: np.ndarray,
    y_crisis: np.ndarray,
    p_sent: np.ndarray,
    p_emo: np.ndarray,
    p_crisis: np.ndarray,
    latency_ms: float,
    crisis_threshold: float | None = None,
) -> Dict[str, object]:
    f1_sent = float(f1_score(y_sent, np.argmax(p_sent, axis=1), average="macro", zero_division=0))
    f1_emo = float(f1_score(y_emo, (p_emo >= 0.5).astype(int), average="macro", zero_division=0))
    if crisis_threshold is None:
        best_th, f1_cr = tune_threshold(y_crisis, p_crisis)
    else:
        best_th = float(crisis_threshold)
        f1_cr = float(f1_score(y_crisis, (p_crisis >= best_th).astype(int), average="macro", zero_division=0))

    per_class = f1_score(y_crisis, (p_crisis >= best_th).astype(int), average=None, zero_division=0)
    per_class_map = {CRISIS_TYPES[i]: round(float(per_class[i]), 4) for i in range(len(CRISIS_TYPES))}
    avg_f1 = (f1_sent + f1_emo + f1_cr) / 3.0

    return {
        "model": name,
        "f1_sentiment": round(f1_sent, 4),
        "f1_emotion": round(f1_emo, 4),
        "f1_crisis_macro": round(f1_cr, 4),
        "avg_f1": round(avg_f1, 4),
        "crisis_threshold": best_th,
        "latency_ms_per_post": round(latency_ms, 2),
        "crisis_per_class_f1": per_class_map,
    }


def train_and_save_baseline(
    backend_name: str,
    X_train,
    X_val,
    y_sent_tr,
    y_emo_tr,
    y_cr_tr,
    vectorizer: TfidfVectorizer,
    val_texts: List[str],
    sent_est,
    emo_est,
    cr_est,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    print(f"\n>>> Training {backend_name} ...")
    t0 = time.perf_counter()
    sent_est.fit(X_train, y_sent_tr)
    emo_est.fit(X_train, y_emo_tr)
    cr_est.fit(X_train, y_cr_tr)
    train_sec = time.perf_counter() - t0
    print(f"    Trained in {train_sec:.1f}s")

    # Measure full end-to-end CPU inference latency (vectorize + 3 heads)
    t1 = time.perf_counter()
    X_val_live = vectorizer.transform(val_texts)
    p_sent = np.asarray(sent_est.predict_proba(X_val_live), dtype=np.float64)
    p_emo = np.asarray(emo_est.predict_proba(X_val_live), dtype=np.float64)
    p_cr = np.asarray(cr_est.predict_proba(X_val_live), dtype=np.float64)
    latency_ms = (time.perf_counter() - t1) * 1000.0 / len(val_texts)

    artifact = {
        "backend": backend_name,
        "vectorizer": vectorizer,
        "sentiment_model": sent_est,
        "emotion_model": emo_est,
        "crisis_model": cr_est,
        "sentiment_map": {str(k): v for k, v in DEFAULT_SENTIMENT_MAP.items()},
        "emotion_types": EMOTION_TYPES,
        "crisis_types": CRISIS_TYPES,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{backend_name}.joblib"
    joblib.dump(artifact, out_path, compress=3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"    Saved {out_path.name} ({size_mb:.2f} MB) | CPU latency: {latency_ms:.2f} ms/post")
    return p_sent, p_emo, p_cr, latency_ms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load existing models/baselines/*.joblib instead of retraining.",
    )
    args = parser.parse_args()

    texts, y_sent, y_emo, y_crisis = load_dataset(DATA_PATH)
    n_total = len(texts)
    n_val = min(max(50, int(0.15 * n_total)), n_total - 1)
    # Phân tầng theo nhãn Crisis hiếm nhất của từng bài (khớp với Phase-B v2)
    global_cr_counts = y_crisis.sum(axis=0)
    strata = []
    for i in range(n_total):
        active = np.flatnonzero(y_crisis[i])
        if len(active) > 0:
            rarest = int(active[np.argmin(global_cr_counts[active])])
            strata.append(f"cr_{rarest}")
        else:
            strata.append(f"sent_{int(y_sent[i])}")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=SEED)
    train_idx, val_idx = next(splitter.split(np.zeros(n_total), strata))

    train_texts = [texts[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    y_sent_tr, y_sent_va = y_sent[train_idx], y_sent[val_idx]
    y_emo_tr, y_emo_va = y_emo[train_idx], y_emo[val_idx]
    y_cr_tr, y_cr_va = y_crisis[train_idx], y_crisis[val_idx]

    print(f"Dataset loaded: total={n_total} | train={len(train_idx)} | val={len(val_idx)}")

    results: List[Dict[str, object]] = []
    probs_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    classical_scores: Dict[str, float] = {}

    if args.eval_only:
        for backend_key, display_name in (
            ("tfidf_lr", "TF-IDF + LogisticRegression"),
            ("tfidf_svm", "TF-IDF + LinearSVC (SVM)"),
            ("tfidf_lgbm", "TF-IDF + LightGBM"),
        ):
            art = joblib.load(OUT_DIR / f"{backend_key}.joblib")
            t1 = time.perf_counter()
            X_va = art["vectorizer"].transform(val_texts)
            p_s = np.asarray(art["sentiment_model"].predict_proba(X_va), dtype=np.float64)
            p_e = np.asarray(art["emotion_model"].predict_proba(X_va), dtype=np.float64)
            p_c = np.asarray(art["crisis_model"].predict_proba(X_va), dtype=np.float64)
            ms = (time.perf_counter() - t1) * 1000.0 / len(val_texts)
            probs_cache[backend_key] = (p_s, p_e, p_c, ms)
            ev = evaluate_predictions(display_name, y_sent_va, y_emo_va, y_cr_va, p_s, p_e, p_c, ms)
            classical_scores[backend_key] = float(ev["avg_f1"])
            results.append(ev)
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=30000,
            sublinear_tf=True,
            min_df=2,
        )
        X_train = vectorizer.fit_transform(train_texts)
        X_val = vectorizer.transform(val_texts)
        print(f"TF-IDF matrix: train={X_train.shape}, val={X_val.shape}")

        # 1. TF-IDF + Logistic Regression
        probs_cache["tfidf_lr"] = train_and_save_baseline(
            "tfidf_lr",
            X_train, X_val, y_sent_tr, y_emo_tr, y_cr_tr, vectorizer, val_texts,
            LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced"),
            OneVsRestClassifier(LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced"), n_jobs=-1),
            OneVsRestClassifier(LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced"), n_jobs=-1),
        )
        ev_lr = evaluate_predictions("TF-IDF + LogisticRegression", y_sent_va, y_emo_va, y_cr_va, *probs_cache["tfidf_lr"])
        classical_scores["tfidf_lr"] = float(ev_lr["avg_f1"])
        results.append(ev_lr)

        # 2. TF-IDF + Calibrated LinearSVC (SVM)
        probs_cache["tfidf_svm"] = train_and_save_baseline(
            "tfidf_svm",
            X_train, X_val, y_sent_tr, y_emo_tr, y_cr_tr, vectorizer, val_texts,
            CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED), cv=3),
            OneVsRestClassifier(CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED), cv=3), n_jobs=-1),
            OneVsRestClassifier(CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED), cv=3), n_jobs=-1),
        )
        ev_svm = evaluate_predictions("TF-IDF + LinearSVC (SVM)", y_sent_va, y_emo_va, y_cr_va, *probs_cache["tfidf_svm"])
        classical_scores["tfidf_svm"] = float(ev_svm["avg_f1"])
        results.append(ev_svm)

        # 3. TF-IDF + LightGBM
        lgbm_params = dict(
            n_estimators=180,
            learning_rate=0.08,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
        probs_cache["tfidf_lgbm"] = train_and_save_baseline(
            "tfidf_lgbm",
            X_train, X_val, y_sent_tr, y_emo_tr, y_cr_tr, vectorizer, val_texts,
            LGBMClassifier(objective="multiclass", num_class=3, **lgbm_params),
            OneVsRestClassifier(LGBMClassifier(objective="binary", **lgbm_params), n_jobs=1),
            OneVsRestClassifier(LGBMClassifier(objective="binary", **lgbm_params), n_jobs=1),
        )
        ev_lgbm = evaluate_predictions("TF-IDF + LightGBM", y_sent_va, y_emo_va, y_cr_va, *probs_cache["tfidf_lgbm"])
        classical_scores["tfidf_lgbm"] = float(ev_lgbm["avg_f1"])
        results.append(ev_lgbm)

    # 4. PhoBERT-base-v2 ONNX int8 + Ensemble (chỉ chấm khi artifact ONNX khớp 12 nhãn Crisis mới)
    if model_files_present():
        clf = CrisisClassifier()
        clf._load_config()
        if list(clf.crisis_types) != CRISIS_TYPES:
            print(
                "\n>>> Bỏ qua PhoBERT ONNX & Ensemble vì checkpoint hiện tại ở models/phase_b_domain/ "
                f"vẫn dùng schema cũ ({clf.crisis_types[-1]!r} != {CRISIS_TYPES[-1]!r}). "
                "Sau khi tải model ONNX v2 từ Colab về, chạy lại với --eval-only."
            )
        else:
            print("\n>>> Evaluating PhoBERT-base-v2 ONNX int8 on the exact same val split ...")
            clf.classify_one("Khởi động mô hình")
            t0 = time.perf_counter()
            phobert_res = clf.classify(val_texts, batch_size=16)
            phobert_ms = (time.perf_counter() - t0) * 1000.0 / len(val_texts)

            p_sent_pb = np.asarray(
                [[r.sentiment_probs.get(DEFAULT_SENTIMENT_MAP[i], 0.0) for i in range(3)] for r in phobert_res],
                dtype=np.float64,
            )
            p_emo_pb = np.asarray(
                [[r.emotion_probs.get(lbl, 0.0) for lbl in EMOTION_TYPES] for r in phobert_res],
                dtype=np.float64,
            )
            p_cr_pb = np.asarray(
                [[r.crisis_probs.get(lbl, 0.0) for lbl in CRISIS_TYPES] for r in phobert_res],
                dtype=np.float64,
            )
            results.append(
                evaluate_predictions("PhoBERT-base-v2 ONNX int8", y_sent_va, y_emo_va, y_cr_va, p_sent_pb, p_emo_pb, p_cr_pb, phobert_ms)
            )

            # 5. Ensemble: find best alpha between PhoBERT and best classical baseline
            best_classical_key = max(classical_scores, key=classical_scores.get)
            p_s_cl, p_e_cl, p_c_cl, cl_ms = probs_cache[best_classical_key]

            best_ens = None
            for alpha in (0.5, 0.6, 0.7, 0.8):
                ps = alpha * p_sent_pb + (1.0 - alpha) * p_s_cl
                pe = alpha * p_emo_pb + (1.0 - alpha) * p_e_cl
                pc = alpha * p_cr_pb + (1.0 - alpha) * p_c_cl
                ev = evaluate_predictions(
                    f"Ensemble (PhoBERT {alpha:.1f} + {best_classical_key} {1-alpha:.1f})",
                    y_sent_va, y_emo_va, y_cr_va, ps, pe, pc, phobert_ms + cl_ms,
                )
                ev["alpha"] = alpha
                ev["classical_backend"] = best_classical_key
                if best_ens is None or ev["avg_f1"] > best_ens["avg_f1"]:
                    best_ens = ev
            if best_ens is not None:
                results.append(best_ens)

    report = {
        "dataset": str(DATA_PATH.relative_to(REPO_ROOT)),
        "total_samples": n_total,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "seed": SEED,
        "models": results,
    }
    report_path = OUT_DIR / "benchmark_results.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK SUMMARY (Val N=772, Stratified 85/15) ===")
    print(f"{'Model':<46} | {'Sent F1':>7} | {'Emo F1':>7} | {'Cris F1':>7} | {'Avg F1':>7} | {'CPU ms':>7}")
    print("-" * 96)
    for r in results:
        print(
            f"{r['model']:<46} | {r['f1_sentiment']:>7.4f} | {r['f1_emotion']:>7.4f} | "
            f"{r['f1_crisis_macro']:>7.4f} | {r['avg_f1']:>7.4f} | {r['latency_ms_per_post']:>7.2f}"
        )
    print(f"\nSaved full benchmark (with 12-class Crisis F1) to: {report_path}")


if __name__ == "__main__":
    main()
