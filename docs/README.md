# Tài Liệu Hệ Thống: Real-Time Reputation & Crisis Monitoring

> Hệ thống giám sát danh tiếng và phát hiện khủng hoảng truyền thông thời gian thực trên mạng xã hội và báo chí đa ngôn ngữ.

---

## 📌 Giới Thiệu Tổng Quan

Hệ thống **Real-Time Reputation & Crisis Monitoring** được thiết kế để tự động thu thập, chuẩn hóa, phân tích sắc thái cảm xúc, nhận diện thương hiệu mục tiêu và phát hiện sớm các nguy cơ khủng hoảng danh tiếng cho doanh nghiệp từ các luồng thảo luận công khai (Facebook, TikTok, YouTube, Threads, X/Twitter, Google News, báo chí trực tuyến).

Hệ thống kết hợp sức mạnh của kiến trúc xử lý dữ liệu lớn thời gian thực (**Apache Kafka**, **PySpark Structured Streaming**, **TimescaleDB / PostgreSQL**, **Streamlit**) cùng với mô hình học sâu xử lý ngôn ngữ tự nhiên đa ngôn ngữ (**XLM-RoBERTa** đa nhiệm tối ưu với **ONNX int8**).

---

## 📚 Bộ Tài Liệu Kỹ Thuật

Bộ tài liệu hệ thống được cấu trúc thành 3 phần trọng tâm:

| STT | Tài liệu | Mô tả nội dung chính |
|:---:|:---|:---|
| 1 | **Kiến trúc tổng thể hệ thống (System Architecture)** | Sơ đồ kiến trúc tổng quan end-to-end, luồng dữ liệu 6 giai đoạn, nguyên lý vận hành thời gian thực, cơ chế chịu lỗi, cân bằng tải và khả năng mở rộng. |
| 2 | **Kiến trúc dữ liệu (Data Architecture)** | Vòng đời dữ liệu, đặc tả Kafka Topics & Schema, thiết kế CSDL quan hệ & Hypertables TimescaleDB, bộ tín hiệu chuẩn hóa Apify, và công thức toán học tính điểm rủi ro ($CRS$, $BCI$, Gating rules). |
| 3 | **Các thành phần của hệ thống (System Components)** | Chi tiết các module: Thu thập dữ liệu (Ingestion), Chuẩn hóa & Liên kết thực thể (Entity Linking 4-tier), Bộ mã hóa NLP đa nhiệm (XLM-RoBERTa ONNX), Xử lý luồng (PySpark), Lưu trữ (TimescaleDB) và Cảnh báo (Streamlit / Webhooks / LLM Feedback). |
| 4 | **Module Nhận diện & Liên kết thực thể (Entity Recognition & Linking)** | Tài liệu chuyên sâu về module xử lý ngôn ngữ & liên kết thương hiệu: Chuẩn hóa Unicode/Teencode/Hashtags, Bộ sinh ứng viên 4 tầng (Aho-Corasick/Fuzzy), Khử nhập nhằng từ viết tắt bằng Contextual Cues, Phân tách đa thương hiệu với thẻ `[E]...[/E]` và đo lường hiệu năng. |

---

## 🚀 Trục Công Nghệ Cốt Lõi

```
[Apify Actors / Web Scrapers]
             │ (JSON Records)
             ▼
      [Apache Kafka] (Topic: raw_mentions)
             │
             ▼
[PySpark Structured Streaming Engine]
   ├── Normalization (Unicode NFC, Teencode, Hashtag split)
   ├── 4-Tier Multilingual Entity Linking & Disambiguation
   ├── Target-Dependent Sentiment Markup ([E]...[/E])
   ├── Multi-Task NLP Inference via ONNX int8 (< 60s micro-batch)
   ├── Post Scoring: Crisis Risk Score (CRS)
   └── Sliding Windows & Anomaly Burst Detection (BCI)
             │
     ┌───────┴───────────────────┐
     ▼                           ▼
[TimescaleDB / PostgreSQL]   [Kafka: alerts Topic]
 (Hypertables & Catalog)       (Slack / Telegram / SMS)
     │
     ▼
[Streamlit Realtime Dashboard]
```

---

## 🎯 Chỉ Số Đo Lường Nổi Bật

- **Độ trễ đầu cuối (Pipeline Lag):** $\le 60\text{s}$ cho $95\%$ bài viết từ Kafka đến hiển thị trên Streamlit Dashboard.
- **Thang điểm kép:**
  - $CRS \in [0, 100]$: Điểm rủi ro khủng hoảng của **từng bài viết đơn lẻ** kết hợp rủi ro nội dung ($C$), ảnh hưởng nguồn ($S$) và sức lan truyền ($P$).
  - $BCI \in [0, 100]$: Chỉ số khủng hoảng **cấp thương hiệu** theo cửa sổ trượt (5m, 15m, 60m, 24h) phát hiện đột biến khối lượng, gia tăng tiêu cực và phân tán đa kênh.
- **5 Cấp độ cảnh báo & Hành động (0 - Bình thường $\rightarrow$ 4 - Khẩn cấp):** Phân định rõ ràng thời hạn phản hồi (SLA) từ 60 phút, 15 phút đến phản ứng lập tức.
