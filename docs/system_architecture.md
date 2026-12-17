# Kiến Trúc Tổng Thể Hệ Thống (System Architecture)

> **Dự án:** Real-Time Reputation & Crisis Monitoring  
> **Phiên bản:** 1.0 (Production-Ready Architecture)  
> **Tài liệu liên quan:** Kiến trúc dữ liệu | Các thành phần hệ thống

---

## 1. Bối Cảnh & Mục Tiêu Hệ Thống

Khủng hoảng danh tiếng (Reputation Crisis) là hiện tượng lượng thảo luận tiêu cực về một thương hiệu bùng nổ bất thường trong thời gian ngắn, có nguy cơ lan rộng trên mạng xã hội và truyền thông, gây tổn thất nghiêm trọng về doanh thu, hình ảnh thương hiệu, pháp lý hoặc giá trị vốn hóa. 

Một bài viết tiêu cực đơn lẻ chưa cấu thành khủng hoảng. Khủng hoảng là sự giao thoa nguy hiểm của ba yếu tố:
1. **Nội dung độc hại / nghiêm trọng** (lừa đảo, ngộ độc, rò rỉ dữ liệu, sự cố an toàn, pháp lý).
2. **Sức ảnh hưởng của người đăng** (KOLs, báo chí chính thống, tài khoản tích xanh, lượng người theo dõi lớn).
3. **Tốc độ lan truyền và gia tốc chia sẻ** (tốc độ tăng tương tác $v_t$, gia tốc bùng nổ $a_t$).

Hệ thống được thiết kế nhằm đạt được các mục tiêu kỹ thuật cốt lõi:
- **Độ trễ đầu cuối cực thấp (Low Latency):** Phân tích và đưa ra chỉ số rủi ro trong vòng dưới **60 giây** từ khi bài viết được cào về qua API.
- **Xử lý đa ngôn ngữ bản địa:** Hỗ trợ xử lý sâu tiếng Việt, tiếng Anh và văn bản pha trộn (code-switching Anh - Việt, teencode, viết tắt).
- **Phân tách thực thể đa thương hiệu (Target-dependent Sentiment):** Tránh báo động sai khi một bài viết so sánh nhiều thương hiệu (ví dụ: khen sản phẩm thương hiệu A nhưng chê đối thủ B).
- **Phát hiện bất thường kép:** Kết hợp cảnh báo bài viết đơn lẻ ($CRS \ge 70$) và phát hiện bùng nổ cấp thương hiệu ($BCI \ge 70$, $Z\text{-score} \ge 3.5$).

---

## 2. Sơ Đồ Kiến Trúc Cấp Cao (High-Level Architecture)

Kiến trúc hệ thống được xây dựng theo mô hình **Stream Processing Lambda / Kappa-oriented Architecture**, trong đó dữ liệu luân chuyển liên tục qua các tầng độc lập:

```mermaid
flowchart TD
    subgraph INGESTION["1. TẦNG THU THẬP DỮ LIỆU (Ingestion Layer)"]
        A1["Apify Actors / Token Pool<br/>(Facebook, X/Twitter, Reddit...)"]
        A2["Reddit Free JSON & JSONL Crawlers<br/>(Reddit .json / Arctic Shift / Local JSONL)"]
        A3["Adapter & Schema Normalizer<br/>(Chuẩn hóa schema raw_mentions, SQLite Spool)"]
        A1 --> A3
        A2 --> A3
    end

    subgraph MESSAGING["2. TẦNG TRUNG CHUYỂN DỮ LIỆU (Message Broker)"]
        K1[("Kafka Topic: raw_mentions<br/>(Partitioned by post_id, Retention 7 days)")]
        K2[("Kafka Topic: alerts<br/>(Sự kiện cảnh báo cấp 1..4)")]
        K3[("Kafka Topic: dead_letter<br/>(Bản ghi lỗi format / parse)")]
        A3 -->|Produce| K1
        A3 -.->|Error| K3
    end

    subgraph PROCESSING["3. TẦNG XỬ LÝ LUỒNG & AI (Stream Processing & NLP Engine)"]
        P1["PySpark Structured Streaming<br/>(Watermarking 10m, Micro-batch 15-30s)"]
        
        subgraph NLP_PIPELINE["Chuỗi Xử Lý Ngôn Ngữ & Liên Kết Thực Thể"]
            N1["Text Normalizer<br/>(Unicode NFC, Teencode, Hashtag split)"]
            N2["Candidate Generator (4 Tiers)<br/>(Metadata -> Aho-Corasick -> Fuzzy -> NER)"]
            N3["Contextual Disambiguator<br/>(Cues matching, Thresholding >= 0.8)"]
            N4["Target-Dependent Formatter<br/>(Bọc nhãn [E]...[/E], phân tách Primary/Competitor)"]
            N5["Multi-Task XLM-RoBERTa (ONNX int8)<br/>(Sentiment, Emotion, Crisis Type, Spam)"]
            N6["Calibrated Probability<br/>(Isotonic Regression ECE <= 0.05)"]
        end

        subgraph SCORING["Tính Toán Chỉ Số Khủng Hoảng"]
            S1["Crisis Risk Score (CRS)<br/>100 * (0.40 C + 0.25 S + 0.35 P)"]
            S2["Sliding Windows Aggregation<br/>(5m, 15m, 60m, 24h)"]
            S3["Anomaly Burst Detection<br/>(Z-Score, EWMA, CUSUM, MinHash LSH)"]
            S4["Brand Crisis Index (BCI)<br/>(0.30 A_vol + 0.25 A_neg + 0.30 A_crit + 0.15 A_diff)"]
        end

        K1 -->|Subscribe| P1
        P1 --> N1 --> N2 --> N3 --> N4 --> N5 --> N6
        N6 --> S1 --> S2 --> S3 --> S4
    end

    subgraph STORAGE["4. TẦNG LƯU TRỮ (TimescaleDB / PostgreSQL)"]
        DB1[("brand_registry<br/>(Catalog thương hiệu, aliases, products)")]
        DB2[("raw_posts<br/>(Lưu vết bài gốc thô 1 bản/post_id)")]
        DB2E[("post_entities<br/>(Chi tiết liên kết thực thể theo brand)")]
        DB3[("posts_scored<br/>(Hypertable 1d chunk, Target sentiment, CRS)")]
        DB4[("engagement_snapshots<br/>(Hypertable 1d chunk, Likes/Comments/Shares history)")]
        DB5[("brand_metrics<br/>(Hypertable 7d chunk, BCI, Z-score, Anomaly)")]
        DB6[("alerts<br/>(Lịch sử cảnh báo & feedback nhân sự)")]
    end

    subgraph SERVING["5. TẦNG TRỰC QUAN HÓA & CẢNH BÁO (Serving & Alerting)"]
        G1["Streamlit Dashboard<br/>(Realtime BCI, Time Series, High-risk Posts, Alert Feedback)"]
        W1["Alert Notification Webhook<br/>(Telegram, Slack, SMS, PagerDuty)"]
        LLM1["Offline LLM Enrichment<br/>(Tóm tắt nguyên nhân & gợi ý đối sách)"]
        HUMAN["Đội Ngũ Phản Ứng Khủng Hoảng / PR<br/>(Xác nhận / Phản hồi đúng sai)"]
    end

    S1 -->|Upsert foreachBatch| DB2
    S1 -->|Upsert foreachBatch| DB2E
    S1 -->|Upsert foreachBatch| DB3
    S1 -->|Upsert foreachBatch| DB4
    S4 -->|Upsert foreachBatch| DB5
    S4 -->|Trigger Level >= 1| DB6
    S4 -->|Publish Alert Event| K2
    DB1 -.->|Broadcast Catalog| P1

    DB3 -->|Query DataSource| G1
    DB5 -->|Query DataSource| G1
    K2 -->|Consume| W1
    W1 --> HUMAN
    DB6 <-->|Log & Feedback| HUMAN
    DB6 -->|Async Batch Read| LLM1
    LLM1 -->|Write Summary| DB6
```

---

## 3. Luồng Dữ Liệu End-to-End (Data Flow 6 Giai Đoạn)

Quy trình xử lý dữ liệu được thiết kế thành một đường ống tuần hoàn, tối ưu hóa qua 6 giai đoạn:

```mermaid
sequenceDiagram
    autonumber
    participant Scraper as Apify Crawlers
    participant Kafka as Kafka (raw_mentions)
    participant Spark as PySpark Streaming
    participant ONNX as ONNX Runtime int8
    participant DB as TimescaleDB
    participant Alert as Kafka (alerts) / Webhook
    participant Dashboard as Streamlit Dashboard

    Scraper->>Kafka: Đẩy bài viết thô (JSON schema chuẩn hóa)
    Kafka->>Spark: Đọc batch streaming (trigger = 15-30s)
    Spark->>Spark: Chuẩn hóa text & Liên kết thực thể 4-tier
    Spark->>Spark: Đóng gói bản ghi dạng [E] Brand [/E]
    Spark->>ONNX: Suy luận song song trên CPU Executor (mapInPandas)
    ONNX-->>Spark: Trả về sentiment, emotion, crisis_type, spam probabilities
    Spark->>Spark: Kích hoạt crisis_type theo ngưỡng, lấy max taxonomy thành severity_topic
    Spark->>Spark: Tính điểm CRS & kiểm tra Gating Rules
    Spark->>DB: Upsert posts_scored, raw_posts & engagement_snapshots
    Spark->>Spark: Tính cửa sổ trượt (sliding window) & điểm BCI
    Spark->>DB: Upsert brand_metrics
    alt BCI >= 50 hoặc n_high >= 3 hoặc CRS >= 70
        Spark->>DB: Ghi bản ghi vào bảng alerts
        Spark->>Alert: Đẩy sự kiện cảnh báo sang Kafka topic alerts
        Alert->>Alert: Bắn tin nhắn Slack / Telegram tức thì
    end
    Dashboard->>DB: Truy vấn trực tiếp & tự động làm mới (tùy chọn 15s-60s)
```

### Chi tiết 6 giai đoạn xử lý:

1. **Giai đoạn 1 - Thu thập dữ liệu (Ingestion):**
   - Các Actor trên Apify cào bài viết công khai theo định kỳ hoặc lắng nghe webhook.
   - Dữ liệu trước khi vào Kafka được chuyển đổi qua bộ **Adapter** để đồng nhất định dạng trường và kiểm tra hợp lệ. Giá trị `followers` và `verified` bị thiếu được giữ là `null`; fallback chỉ áp dụng ở tầng tính điểm.

2. **Giai đoạn 2 - Trung chuyển thông điệp (Messaging):**
   - Đẩy vào topic `raw_mentions` có phân vùng theo khóa `post_id` để đảm bảo các lần quét lại tương tác của cùng một bài viết luôn vào chung một partition.

3. **Giai đoạn 3 - Tiền xử lý & Liên kết thương hiệu (Entity Linking):**
   - Chuẩn hóa Unicode NFC, xử lý teencode tiếng Việt, tách hashtag CamelCase (`#VinFastLuaDao` $\rightarrow$ `VinFast Lừa Đảo`).
   - Bộ sinh ứng viên 4 tầng (Metadata $\rightarrow$ Exact Aho-Corasick $\rightarrow$ Fuzzy RapidFuzz $\rightarrow$ NER).
   - Giải nghĩa từ viết tắt nhập nhằng (Contextual Disambiguation): Kiểm tra từ khóa ngữ cảnh (ví dụ: `VF` chỉ liên kết tới `VinFast` khi có mặt các từ như *xe, pin, sạc, oto, ô tô, ev, xanh sm*).
   - Đóng gói thẻ thực thể phụ thuộc mục tiêu `[E] Thương hiệu [/E]` và phân định vai trò `primary` hay `competitor`.

4. **Giai đoạn 4 - Suy luận AI Đa nhiệm (Deep Learning NLP Inference):**
   - Mô hình nền tảng **XLM-RoBERTa** được lượng tử hóa sang **ONNX int8**, chạy suy luận đa luồng phân tán trên các Spark Executor thông qua `mapInPandas`.
   - Dự đoán đồng thời 4 nhiệm vụ: Sentiment, Emotion (7 nhãn đa nhãn), Crisis Type (12 nhóm đa nhãn), Spam Detection.
   - `severity_topic` là trọng số taxonomy lớn nhất của các nhãn `crisis_type` vượt ngưỡng; bốn nhóm nhạy cảm dùng ngưỡng thấp hơn. Mô hình không có đầu phân loại severity.
   - Đầu ra xác suất được cân chỉnh qua hàm **Isotonic Regression** đảm bảo $ECE \le 0.05$.

5. **Giai đoạn 5 - Tính toán chỉ số & Phát hiện bất thường (Scoring & Anomaly):**
   - Tính điểm $CRS$ cho từng bài viết đơn lẻ với các quy tắc chặn trần (Gating) và sàn tín hiệu (Hard Floor).
   - Tổng hợp chỉ số cấp thương hiệu theo các cửa sổ trượt (5 phút, 15 phút, 60 phút, 24 giờ).
   - So sánh với đường cơ sở lịch sử 14 ngày (Poisson / Z-score, EWMA) để tính điểm $BCI$.

6. **Giai đoạn 6 - Lưu trữ, Trực quan hóa & Cảnh báo (Storage & Alerting):**
   - Ghi dữ liệu đồng thời vào TimescaleDB (bảng Hypertables đã thiết lập chunking và compression).
   - Đẩy cảnh báo sang topic `alerts` nếu chỉ số đạt cấp độ 1 trở lên.
   - Streamlit Dashboard truy vấn trực tiếp TimescaleDB để hiển thị chỉ số $BCI$, biểu đồ diễn biến, danh sách bài nguy hiểm và quản lý/phản hồi cảnh báo.

---

## 4. Nguyên Lý Thiết Kế Hệ Thống (Key Design Principles)

| Nguyên lý | Hiện thực hóa trong hệ thống | Lợi ích đạt được |
|:---|:---|:---|
| **Lọc sớm (Early Filtering)** | Lọc bỏ ngay các bài viết không nhận diện được thương hiệu (`brand_id == null`) trước khi gọi mô hình NLP. | Tiết kiệm hơn **60% chi phí tính toán GPU/CPU** cho các nội dung không liên quan. |
| **Tách biệt vai trò (Target-Dependent)** | Đóng gói thực thể bằng token `[E]...[/E]` và tạo bản ghi riêng cho từng thương hiệu. | Ngăn ngừa việc một bài khen thương hiệu đối tác nhưng chê thương hiệu mục tiêu bị gán nhãn sai. |
| **Tối ưu hóa Micro-batch (ONNX int8)** | Sử dụng ONNX Runtime với mô hình đã lượng tử hóa int8 trong hàm `mapInPandas` của PySpark. | Đảm bảo tốc độ suy luận $\le 30\text{ms}$/bài trên CPU phổ thông, không phụ thuộc cụm GPU đắt đỏ. |
| **Khả năng chịu lỗi & Chống lặp (Idempotency)** | Thiết kế cơ chế `ON CONFLICT DO UPDATE` (Upsert) dựa trên khóa chính tự nhiên `(post_id, brand_id, created_at)`. | Xử lý an toàn các thông điệp bị gửi trùng lặp từ Kafka mà không làm sai lệch số liệu thống kê. |
| **Human-in-the-Loop** | Bảng `alerts` lưu lại cờ `feedback_correct` và ghi chú của chuyên viên trực. | Tạo tập dữ liệu phản hồi thực tế để tinh chỉnh lại mô hình NLP và trọng số $CRS$/$BCI$ theo tháng. |

---

## 5. Cơ Chế Xử Lý Thời Gian Thực & Khả Năng Mở Rộng

### 5.1. Xử lý dữ liệu trễ và Watermarking
Trong môi trường mạng xã hội, dữ liệu cào về có thể bị trễ so với thời gian đăng thực tế (`scraped_at > created_at`). Hệ thống áp dụng cơ chế **Watermarking** của Spark Structured Streaming:
- Cấu hình watermark: `withWatermark("created_at", "10 minutes")` đối với cửa sổ trượt tính điểm.
- Các bài viết đến trễ trong vòng 10 phút vẫn được cộng dồn chính xác vào cửa sổ tính toán; bài trễ hơn sẽ được cập nhật trực tiếp vào cơ sở dữ liệu qua nhánh lưu vết lịch sử.

### 5.2. Chu kỳ quét lại tương tác (Re-scraping Loop)
Khủng hoảng danh tiếng có tính chất leo thang theo thời gian. Một bài viết lúc mới đăng có thể ít tương tác nhưng 2 giờ sau lại trở thành "tâm bão". Do đó, hệ thống xây dựng cơ chế **Re-scraping**:
- Các bài viết có rủi ro tiềm tàng ($neg\_prob \ge 0.5$ hoặc có tốc độ tăng tương tác ban đầu cao) được đưa vào danh sách theo dõi để quét lại sau mỗi $3 - 5$ phút.
- Mỗi lần quét lại tạo ra một bản ghi trong `engagement_snapshots` để tính đạo hàm bậc 1 ($v_t$) và đạo hàm bậc 2 ($a_t$) của mức độ tương tác.

### 5.3. Khả năng mở rộng (Horizontal Scalability)
- **Kafka:** Tăng số lượng partitions trên topic `raw_mentions` (khuyến nghị 6 - 12 partitions cho luồng bài viết lớn).
- **PySpark Workers:** Tự động mở rộng số lượng worker executors tương ứng với số partitions của Kafka để chạy suy luận ONNX song song.
- **TimescaleDB:** Sử dụng cơ chế Hypertables phân vùng tự động theo ngày (`chunk_time_interval = 1 day`), kích hoạt tính năng nén tự động theo `brand_id` sau 7 ngày để giảm tới **80% dung lượng đĩa**.

---

## 6. Mô Hình Triển Khai Hạ Tầng (Deployment View)

Hệ thống được đóng gói sẵn sàng cho việc triển khai linh hoạt (cục bộ bằng Docker Compose hoặc trên hạ tầng đám mây):

- **Kafka Broker (KRaft Mode):** Cấu hình chuẩn trong `docker-compose.yml` (`confluentinc/cp-kafka:7.5.0` ở chế độ KRaft không dùng ZooKeeper), kèm service `kafka-init` khởi tạo sẵn `raw_mentions`, `dead_letter`, `alerts` và `kafka-ui`.
- **TimescaleDB (PostgreSQL 15):** Khởi tạo schema tự động qua các kịch bản SQL trong `configs/postgres/` (`01_init_schema.sql` .. `04_text_analysis.sql`).
- **Streamlit Dashboard:** Chạy container `streamlit` (`Dockerfile.streamlit`, cổng `8501`) kết nối trực tiếp PostgreSQL/TimescaleDB để trực quan hóa và ghi nhận phản hồi cảnh báo.
- **PySpark Streaming Job:** Chạy container `spark` (`Dockerfile.spark`) hoặc tiến trình Python đọc cấu hình từ `.env`.
