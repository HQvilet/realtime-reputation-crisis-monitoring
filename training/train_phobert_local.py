"""Local Phase-B Domain Fine-Tuning for PhoBERT-base-v2 (3-head Multi-Task).

Replaces the Google Colab notebook (`phase_b_phobert_domain_finetune.ipynb`) for
local CPU/GPU training, Isotonic calibration, and ONNX INT8 export compatible
with `src/processing/crisis_classifier.py`.

Usage:
    python training/train_phobert_local.py
    python training/train_phobert_local.py --epochs 8 --batch-size 16
    python training/train_phobert_local.py --data data/training/bkai_labeled_final.jsonl --output-dir models/phase_b_domain
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.crisis_classifier import (
    DEFAULT_CRISIS_TYPES,
    DEFAULT_EMOTION_TYPES,
    DEFAULT_SENTIMENT_MAP,
)

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "training" / "bkai_labeled_final.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "phase_b_domain"
DEFAULT_ENCODER = "vinai/phobert-base-v2"

SENTIMENT_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
EMOTION_TYPES = list(DEFAULT_EMOTION_TYPES)
CRISIS_TYPES = list(DEFAULT_CRISIS_TYPES)
EMOTION_TO_ID = {name: i for i, name in enumerate(EMOTION_TYPES)}
CRISIS_TO_ID = {name: i for i, name in enumerate(CRISIS_TYPES)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _segment_text(text: str, use_pyvi: bool = True) -> str:
    if not use_pyvi:
        return text
    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(text)
    except ImportError:
        return text


def load_training_records(
    data_path: Path,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load and deduplicate labeled JSONL records."""
    texts: List[str] = []
    sentiments: List[int] = []
    emotions: List[List[int]] = []
    crises: List[List[int]] = []
    seen = set()

    with data_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            title = str(rec.get("title") or "").strip()
            body = str(rec.get("text") or "").strip()
            text = " ".join(part for part in (title, body) if part)
            if not text:
                continue

            key = rec.get("post_id") or text[:200]
            if key in seen:
                continue
            seen.add(key)

            s_val = SENTIMENT_TO_ID.get(str(rec.get("sentiment") or "").lower().strip())
            if s_val is None:
                continue

            emo_vec = [0] * len(EMOTION_TYPES)
            for emo in rec.get("emotion") or []:
                idx = EMOTION_TO_ID.get(str(emo).lower().strip())
                if idx is not None:
                    emo_vec[idx] = 1

            cri_vec = [0] * len(CRISIS_TYPES)
            raw_crises = rec.get("crisis_type") or rec.get("crisis_types") or []
            if isinstance(raw_crises, str):
                raw_crises = [raw_crises]
            for cri in raw_crises:
                c_name = cri.get("type") if isinstance(cri, dict) else cri
                idx = CRISIS_TO_ID.get(str(c_name or "").lower().strip())
                if idx is not None:
                    cri_vec[idx] = 1

            texts.append(text)
            sentiments.append(s_val)
            emotions.append(emo_vec)
            crises.append(cri_vec)

    return (
        texts,
        np.asarray(sentiments, dtype=np.int64),
        np.asarray(emotions, dtype=np.float32),
        np.asarray(crises, dtype=np.float32),
    )


class CrisisDataset(Dataset):
    """Tokenized multi-task dataset for PhoBERT Phase-B fine-tuning."""

    def __init__(
        self,
        texts: Sequence[str],
        sentiments: np.ndarray,
        emotions: np.ndarray,
        crises: np.ndarray,
        tokenizer,
        *,
        max_len: int = 256,
        use_pyvi: bool = True,
    ) -> None:
        self.texts = [_segment_text(t, use_pyvi=use_pyvi) for t in texts]
        self.sentiments = sentiments
        self.emotions = emotions
        self.crises = crises
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "sentiment": torch.tensor(self.sentiments[idx], dtype=torch.long),
            "emotion": torch.tensor(self.emotions[idx], dtype=torch.float32),
            "crisis": torch.tensor(self.crises[idx], dtype=torch.float32),
        }


class PhoBERTCrisisMultiHeadModel(nn.Module):
    """PhoBERT-base-v2 shared encoder with 3 heads: sentiment, emotion, crisis."""

    def __init__(
        self,
        encoder_path: str,
        *,
        sentiment_weights: Optional[torch.Tensor] = None,
        emotion_pos_weight: Optional[torch.Tensor] = None,
        crisis_pos_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.roberta = AutoModel.from_pretrained(encoder_path)
        hidden = self.roberta.config.hidden_size
        self.drop = nn.Dropout(p=0.2)

        self.sentiment_head = nn.Sequential(
            nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 3)
        )
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, len(EMOTION_TYPES)),
        )
        self.crisis_head = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, len(CRISIS_TYPES)),
        )

        self.loss_sentiment_fn = nn.CrossEntropyLoss(
            weight=sentiment_weights, label_smoothing=0.05
        )
        self.loss_emotion_fn = nn.BCEWithLogitsLoss(pos_weight=emotion_pos_weight)
        self.loss_crisis_fn = nn.BCEWithLogitsLoss(pos_weight=crisis_pos_weight)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return self.drop(output.last_hidden_state[:, 0, :])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentiment_labels: Optional[torch.Tensor] = None,
        emotion_labels: Optional[torch.Tensor] = None,
        crisis_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        cls = self.encode(input_ids, attention_mask)
        logits_sentiment = self.sentiment_head(cls)
        logits_emotion = self.emotion_head(cls)
        logits_crisis = self.crisis_head(cls)

        if sentiment_labels is None:
            return {
                "sentiment": logits_sentiment,
                "emotion": logits_emotion,
                "crisis": logits_crisis,
            }

        loss_s = self.loss_sentiment_fn(logits_sentiment, sentiment_labels)
        loss_e = self.loss_emotion_fn(logits_emotion, emotion_labels)
        loss_c = self.loss_crisis_fn(logits_crisis, crisis_labels)
        total_loss = 1.0 * loss_s + 0.6 * loss_e + 1.5 * loss_c
        return {
            "loss": total_loss,
            "sentiment": logits_sentiment,
            "emotion": logits_emotion,
            "crisis": logits_crisis,
        }


def _compute_class_weights(
    y_sent: np.ndarray,
    y_emo: np.ndarray,
    y_cri: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    counts_s = np.bincount(y_sent, minlength=3).astype(np.float32)
    counts_s = np.maximum(counts_s, 1.0)
    sent_w = counts_s.sum() / (3.0 * counts_s)

    def _pos_weight(mat: np.ndarray) -> np.ndarray:
        pos = np.maximum(mat.sum(axis=0), 1.0)
        neg = np.maximum(len(mat) - pos, 1.0)
        return np.clip(neg / pos, 1.0, 15.0).astype(np.float32)

    return (
        torch.tensor(sent_w, dtype=torch.float32, device=device),
        torch.tensor(_pos_weight(y_emo), dtype=torch.float32, device=device),
        torch.tensor(_pos_weight(y_cri), dtype=torch.float32, device=device),
    )


def evaluate_model(
    model: PhoBERTCrisisMultiHeadModel,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    s_preds, s_true = [], []
    e_probs, e_true = [], []
    c_probs, c_true = [], []

    with torch.no_grad():
        for batch in val_loader:
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            s_preds.extend(torch.argmax(out["sentiment"], dim=-1).cpu().numpy().tolist())
            s_true.extend(batch["sentiment"].numpy().tolist())
            e_probs.append(torch.sigmoid(out["emotion"]).cpu().numpy())
            e_true.append(batch["emotion"].numpy())
            c_probs.append(torch.sigmoid(out["crisis"]).cpu().numpy())
            c_true.append(batch["crisis"].numpy())

    e_prob_mat = np.vstack(e_probs)
    e_true_mat = np.vstack(e_true)
    c_prob_mat = np.vstack(c_probs)
    c_true_mat = np.vstack(c_true)

    f1_s = float(f1_score(s_true, s_preds, average="macro", zero_division=0))
    f1_e = float(f1_score(e_true_mat, (e_prob_mat >= 0.5).astype(int), average="macro", zero_division=0))

    best_th = 0.5
    best_f1_c = -1.0
    for th in np.arange(0.25, 0.71, 0.05):
        score = float(f1_score(c_true_mat, (c_prob_mat >= th).astype(int), average="macro", zero_division=0))
        if score > best_f1_c:
            best_f1_c = score
            best_th = round(float(th), 2)

    per_class = f1_score(
        c_true_mat,
        (c_prob_mat >= best_th).astype(int),
        average=None,
        zero_division=0,
    )
    per_class_map = {name: round(float(val), 4) for name, val in zip(CRISIS_TYPES, per_class)}
    avg_f1 = (f1_s + f1_e + best_f1_c) / 3.0
    return {
        "f1_sentiment": f1_s,
        "f1_emotion": f1_e,
        "f1_crisis": best_f1_c,
        "crisis_threshold": best_th,
        "crisis_per_class_f1": per_class_map,
        "avg_f1": avg_f1,
    }


def export_onnx_and_quantize(
    model: PhoBERTCrisisMultiHeadModel,
    output_dir: Path,
    *,
    max_len: int,
    vocab_size: int,
    quantize: bool = True,
) -> Path:
    """Export trained model to ONNX FP32 and optionally quantize to INT8."""

    class _OnnxWrapper(nn.Module):
        def __init__(self, m: PhoBERTCrisisMultiHeadModel) -> None:
            super().__init__()
            self.model = m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            out = self.model(input_ids, attention_mask)
            return out["sentiment"], out["emotion"], out["crisis"]

    cpu_model = model.to("cpu").eval()
    wrapper = _OnnxWrapper(cpu_model).eval()
    dummy_ids = torch.randint(0, vocab_size, (1, max_len), dtype=torch.long)
    dummy_mask = torch.ones((1, max_len), dtype=torch.long)

    fp32_path = output_dir / "crisis_model_fp32.onnx"
    int8_path = output_dir / "crisis_model_int8.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits_sentiment", "logits_emotion", "logits_crisis"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits_sentiment": {0: "batch_size"},
            "logits_emotion": {0: "batch_size"},
            "logits_crisis": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        return int8_path
    return fp32_path


def fit_sentiment_calibrators(
    model: PhoBERTCrisisMultiHeadModel,
    val_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
) -> Path:
    model.eval()
    probs_sent_list, true_sent_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            probs_sent_list.append(torch.softmax(out["sentiment"], dim=-1).cpu().numpy())
            true_sent_list.extend(batch["sentiment"].numpy().tolist())

    probs_sent = np.vstack(probs_sent_list)
    true_sent = np.asarray(true_sent_list)
    calibrators = []
    for c in range(3):
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(probs_sent[:, c], (true_sent == c).astype(float))
        calibrators.append(ir)

    out_path = output_dir / "sentiment_calibrators.pkl"
    joblib.dump(calibrators, out_path)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local Phase-B PhoBERT multi-task trainer.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to labeled JSONL dataset.")
    parser.add_argument(
        "--encoder",
        default=DEFAULT_ENCODER,
        help="HuggingFace model ID or local shared_encoder directory.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output artifact directory.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-heads", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pyvi", action="store_true", help="Disable pyvi word segmentation.")
    parser.add_argument("--no-calibration", action="store_true", help="Skip Isotonic sentiment calibration.")
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 quantization (keep FP32 ONNX only).")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset split and exit without training.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    set_seed(args.seed)

    if not args.data.is_file():
        print(f"Dataset not found: {args.data}", file=sys.stderr)
        return 1

    texts, y_sent, y_emo, y_cri = load_training_records(args.data)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(texts, y_sent))
    print(f"Loaded {len(texts)} samples (train={len(train_idx)}, val={len(val_idx)}) from {args.data}")

    if args.dry_run:
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device={device} | encoder={args.encoder}")

    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    train_ds = CrisisDataset(
        [texts[i] for i in train_idx],
        y_sent[train_idx],
        y_emo[train_idx],
        y_cri[train_idx],
        tokenizer,
        max_len=args.max_len,
        use_pyvi=not args.no_pyvi,
    )
    val_ds = CrisisDataset(
        [texts[i] for i in val_idx],
        y_sent[val_idx],
        y_emo[val_idx],
        y_cri[val_idx],
        tokenizer,
        max_len=args.max_len,
        use_pyvi=not args.no_pyvi,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    sent_w, emo_pw, cri_pw = _compute_class_weights(
        y_sent[train_idx], y_emo[train_idx], y_cri[train_idx], device
    )
    model = PhoBERTCrisisMultiHeadModel(
        args.encoder,
        sentiment_weights=sent_w,
        emotion_pos_weight=emo_pw,
        crisis_pos_weight=cri_pw,
    ).to(device)

    backbone_params = list(model.roberta.parameters())
    head_params = (
        list(model.sentiment_head.parameters())
        + list(model.emotion_head.parameters())
        + list(model.crisis_head.parameters())
    )
    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_heads, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.output_dir / "best_phase_b.pt"
    best_avg_f1 = -1.0
    best_metrics: Dict[str, object] = {}
    history: List[Dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                sentiment_labels=batch["sentiment"].to(device),
                emotion_labels=batch["emotion"].to(device),
                crisis_labels=batch["crisis"].to(device),
            )
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))
        metrics = evaluate_model(model, val_loader, device)
        metrics["epoch"] = epoch
        metrics["loss"] = round(avg_loss, 4)
        history.append(metrics)

        print(
            f"[Epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} "
            f"f1_s={metrics['f1_sentiment']:.4f} f1_e={metrics['f1_emotion']:.4f} "
            f"f1_c={metrics['f1_crisis']:.4f} avg={metrics['avg_f1']:.4f}"
        )

        if float(metrics["avg_f1"]) > best_avg_f1:
            best_avg_f1 = float(metrics["avg_f1"])
            best_metrics = dict(metrics)
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": metrics}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    if not args.no_calibration:
        cal_path = fit_sentiment_calibrators(model, val_loader, device, args.output_dir)
        print(f"Saved Isotonic sentiment calibrators -> {cal_path}")

    encoder_out = args.output_dir / "shared_encoder_v2"
    encoder_out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(encoder_out))
    model.roberta.config.save_pretrained(str(encoder_out))

    onnx_path = export_onnx_and_quantize(
        model,
        args.output_dir,
        max_len=args.max_len,
        vocab_size=int(model.roberta.config.vocab_size),
        quantize=not args.no_quantize,
    )
    print(f"Saved ONNX model -> {onnx_path}")

    cfg = {
        "phase": "B",
        "base_checkpoint": args.encoder,
        "word_segmenter": "none" if args.no_pyvi else "pyvi",
        "max_len": args.max_len,
        "num_epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr_backbone": args.lr_backbone,
        "lr_heads": args.lr_heads,
        "best_val_avg_f1": best_avg_f1,
        "best_crisis_threshold": best_metrics.get("crisis_threshold", 0.5),
        "best_crisis_per_class_f1": best_metrics.get("crisis_per_class_f1", {}),
        "sentiment_map": DEFAULT_SENTIMENT_MAP,
        "emotion_types": EMOTION_TYPES,
        "crisis_types": CRISIS_TYPES,
        "onnx_outputs": ["logits_sentiment", "logits_emotion", "logits_crisis"],
        "onnx_int8_path": str(onnx_path),
        "training_history": history,
    }
    cfg_path = args.output_dir / "phase_b_config.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase-B config -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
