# Hướng Dẫn Huấn Luyện Mô Hình: Pha A & Pha B Trên Google Colab

Thư mục này chứa 2 notebook huấn luyện mô hình đa nhiệm cho hệ thống **Realtime Reputation & Crisis Monitoring**:
1. **`phase_a_multilingual_pretrain.ipynb`**: Tiền huấn luyện đa nhiệm đa ngôn ngữ (Shared Encoder + Sentiment & Emotion heads).
2. **`phase_b_domain_finetune.ipynb`**: Fine-tuning theo taxonomy khủng hoảng doanh nghiệp (4 heads) + Xuất ONNX int8 cho PySpark.

---

## 🌟 TỔNG QUAN LUỒNG HUẤN LUYỆN 2 PHA

```
[Dữ liệu chuẩn HF Hub]
(UIT-VSFC, UIT-VSMEC, TweetEval)
        │
        ▼
╔══════════════════════════════════════════════════════════╗
║                    PHA A (Colab T4)                      ║
║  - MultiTaskXLMRoberta (Backbone + Sentiment + Emotion)   ║
║  - Temperature Sampler T=2.0                             ║
║  - Xuất Drive: shared_encoder/                           ║
╚══════════════════════════════════════════════════════════╝
        │
        ▼ (Google Drive /shared_encoder/)
╔══════════════════════════════════════════════════════════╗
║                    PHA B (Colab T4)                      ║
║  - Load Shared Encoder từ Pha A                          ║
║  - 4 Heads: Sentiment(3), Emotion(7), Crisis(12), Spam(1)║
║  - Dữ liệu: news_train_clean.jsonl (861 bài báo gắn nhãn) ║
║  - Hiệu chỉnh xác suất (Isotonic Regression)            ║
║  - Xuất ONNX int8: crisis_model_int8.onnx                 ║
╚══════════════════════════════════════════════════════════╝
        │
        ▼
[PySpark Streaming Executor: mapInPandas inference < 60s]
```

---

## 🚀 1. PHA A: Tiền Huấn Luyện Đa Ngôn Ngữ (`phase_a_multilingual_pretrain.ipynb`)

### Cấu hình phần cứng:
- Colab Runtime: **T4 GPU** (15 GB VRAM).
- Tiêu thụ: ~6.5 GB VRAM (`batch_size=16`, `grad_accum=2`, `fp16=True`).
- Thời gian chạy: ~35 - 45 phút.

### Dữ liệu tĩnh:
- **Tiếng Việt Sentiment:** `tridm/UIT-VSFC` (16.000 mẫu, JSON).
- **Tiếng Việt Emotion:** `kornwtp/vi-uit-vsfc-classification` (CSV UIT-VSMEC chuẩn, 7 lớp).
- **Tiếng Anh Sentiment:** `cardiffnlp/tweet_eval` (sentiment subset).
- **Tiếng Anh Emotion:** `cardiffnlp/tweet_eval` (emotion subset, ánh xạ 7 lớp).

### Đầu ra Google Drive (`/MyDrive/crisis_monitoring/models/phase_a_xlm_roberta/`):
- `best_multitask_model.pt`: Checkpoint trọng số tốt nhất.
- `shared_encoder/`: Trọng số bộ mã hóa XLM-RoBERTa đã tiền huấn luyện.
- `sentencepiece.bpe.model`, `tokenizer.json`, `special_tokens_map.json`: Bộ tokenizer.
- `phase_a_config.json`: Cấu hình tham số và kết quả đo đạc.
- `confusion_matrix_vi.png`: Biểu đồ ma trận nhầm lẫn tiếng Việt.

---

## 🎯 2. PHA B: Fine-tuning Khủng Hoảng Doanh Nghiệp (`phase_b_domain_finetune.ipynb`)

### Cấu hình phần cứng:
- Colab Runtime: **T4 GPU**.
- Thời gian chạy: ~10 - 15 phút (5 epochs trên 861 bài báo).

### Dữ liệu đầu vào:
- File `news_train_clean.jsonl` (kết quả từ notebook `llm-one-shot.ipynb`).
- Cell 3 trong notebook hỗ trợ tải trực tiếp file từ máy lên Colab bằng `files.upload()`.

### Kiến trúc mô hình (`CrisisMultiHeadModel`):
| Head | Nhiệm Vụ | Output & Kích Thước | Hàm Mất Mát |
|------|----------|---------------------|-------------|
| **Head 1: Sentiment** | Phân loại sắc thái | 3 logits (neg / neu / pos) | CrossEntropy ($w=1.0$) |
| **Head 2: Emotion** | Phân loại cảm xúc đa nhãn | 7 logits (anger, disgust, fear, sadness, joy, surprise, neutral) | BCEWithLogits ($w=0.6$) |
| **Head 3: Crisis Type** | Phân loại dạng khủng hoảng | 12 logits (multi-label) | BCEWithLogits ($w=1.2$) |
| **Head 4: Spam** | Lọc tin rác / quảng cáo | 1 logit (binary) | BCEWithLogits ($w=0.4$) |

`severity_topic` trong công thức CRS là trọng số tra từ taxonomy theo `crisis_type`, không phải đầu phân loại của mô hình.

### Các bước thực hiện tự động trong notebook Pha B:
1. **Nạp Shared Encoder:** Tải trọng số ấm từ `/MyDrive/crisis_monitoring/models/phase_a_xlm_roberta/shared_encoder`.
2. **Huấn luyện phân tầng (Differential Learning Rate):**
   - Backbone encoder: `lr = 5e-6` (học tinh chỉnh chậm).
   - 4 Task heads (Sentiment, Emotion, Crisis Type, Spam): `lr = 2e-4` (học nhanh).
3. **Hiệu chỉnh xác suất (Probability Calibration):**
   - Dùng **Isotonic Regression / Platt Scaling** trên tập Validation.
   - Xuất `sentiment_calibrators.pkl` và `spam_calibrator.pkl`.
4. **Đóng gói ONNX & Quantization int8:**
   - Xuất mô hình đa đầu ra sang định dạng ONNX FP32 (`opset_version=17`).
   - Lượng tử hóa động sang **ONNX int8** (giảm dung lượng ~75%, tăng tốc inference CPU).
5. **Đo đạc độ trễ (Latency Benchmark):**
   - Mô phỏng quá trình chạy suy luận trên CPU của PySpark executor (`CPUExecutionProvider`).
   - Đảm bảo độ trễ suy luận $\ll 60\text{s}$ (đạt mức ~20 - 50ms/mẫu).
6. **Lưu trữ trên Google Drive:**
   - Toàn bộ kết quả được lưu tại: `/MyDrive/crisis_monitoring/models/phase_b_domain/`.

### Danh mục đầu ra của Pha B trên Google Drive:
```text
Google Drive: /MyDrive/crisis_monitoring/models/phase_b_domain/
├── best_phase_b_model.pt        <-- Checkpoint PyTorch tốt nhất
├── shared_encoder_v2/           <-- Trọng số encoder sau khi tinh chỉnh miền
├── crisis_model_fp32.onnx       <-- Mô hình ONNX đầy đủ
├── crisis_model_int8.onnx       <-- Mô hình ONNX int8 cho PySpark streaming ⭐
├── sentiment_calibrators.pkl    <-- Bộ hiệu chỉnh xác suất Sentiment
├── spam_calibrator.pkl          <-- Bộ hiệu chỉnh xác suất Spam
├── phase_b_config.json          <-- Toàn bộ thông số & lịch sử training
└── training_history_b.png       <-- Biểu đồ Loss & Macro-F1 qua các epoch
```

---

## ⚡ 3. Tích Hợp Vào PySpark Streaming

Mô hình `crisis_model_int8.onnx` sẽ được gọi trong PySpark qua hàm `mapInPandas`:
```python
import onnxruntime as ort

def predict_crisis_batch(iterator):
    session = ort.InferenceSession("crisis_model_int8.onnx", providers=["CPUExecutionProvider"])
    for pdf in iterator:
        # Tokenize pdf["clean_text"] -> input_ids, attention_mask
        # session.run(...) -> logits -> tính CRS (Crisis Reputation Score)
        yield pdf
```
Điều này đảm bảo kiến trúc **Big Data Pipeline** hoạt động ổn định trên cụm máy chủ CPU với độ trễ thấp và độ tin cậy cao!
