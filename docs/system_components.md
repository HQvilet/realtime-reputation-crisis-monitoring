# Các Thành Phần Của Hệ Thống (System Components)

> **Dự án:** Real-Time Reputation & Crisis Monitoring  
> **Phiên bản:** 1.0 (Production-Ready Architecture)  
> **Tài liệu liên quan:** Kiến trúc tổng thể | Kiến trúc dữ liệu

---

## 1. Bản Đồ Thành Phần Hệ Thống (Component Map)

Hệ thống được chia thành 8 khối thành phần phối hợp chặt chẽ:

```mermaid
flowchart TD
    subgraph C1["1. Ingestion Layer"]
        M1["Apify Social Actors"]
        M2["Google News & Press Scraper"]
        M3["Schema Adapter"]
    end

    subgraph C2["2. Messaging Layer"]
        M4["Kafka Broker (raw_mentions)"]
        M5["Kafka Broker (alerts)"]
        M6["Dead Letter Queue"]
    end

    subgraph C3["3. Preprocessing & Entity Linking"]
        M7["TextNormalizer"]
        M8["CandidateGenerator (4 Tiers)"]
        M9["EntityDisambiguator"]
        M10["TargetSentimentFormatter"]
    end

    subgraph C4["4. NLP & Inference Engine"]
        M11["Shared XLM-RoBERTa Encoder"]
        M12["4 Multi-Task Heads"]
        M13["Probability Calibrator"]
        M14["ONNX Runtime int8 Engine"]
    end

    subgraph C5["5. Stream Processing & Scoring"]
        M15["PySpark Structured Streaming"]
        M16["CRS Calculator"]
        M17["Sliding Window Aggregator"]
        M18["Anomaly Burst Detector"]
    end

    subgraph C6["6. Storage Layer"]
        M19["TimescaleDB Hypertables"]
        M20["PostgreSQL Catalog"]
        M21["Python Data Access Objects"]
    end

    subgraph C7["7. Serving & Alerting"]
        M22["Streamlit Realtime Dashboard"]
        M23["Notification Dispatcher"]
    end

    subgraph C8["8. Offline Intelligence & Loop"]
        M24["LLM Zero/One-Shot Labeling"]
        M25["Human Feedback Loop"]
        M26["Model Retraining Pipeline"]
    end

    C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7
    C6 --> C8
    C8 -.->|Update Catalog & Weights| C3
    C8 -.->|Update Model Weights| C4
```

---

## 2. Chi Tiết Từng Thành Phần

### 2.1. Thành Phần 1: Lớp Thu Thập Dữ Liệu (Ingestion Layer)
- **Thành phần:** Mô-đun thu thập và chuẩn hóa dữ liệu mạng xã hội & báo chí
- **Chức năng:**
  - Định kỳ truy vấn các Apify Actor chuyên dụng cho từng nền tảng: Facebook (Fanpage & Group công khai), TikTok, YouTube (kênh video & Shorts), Threads, X/Twitter và Google News RSS.
  - Thu thập các trường cơ sở: `post_id`, `text`, `platform`, `url`, `created_at`, `scraped_at`, cùng bộ ba tương tác `likes`, `comments`, `shares`.
  - Tích hợp lớp **Schema Adapter** để kiểm tra tính hợp lệ của dữ liệu trước khi đẩy vào Message Broker:
    - Nếu trường `followers` bị `null` (do quyền riêng tư của tài khoản hoặc quét trong Group) $\rightarrow$ gán mặc định `null`.
- Nếu trường `verified` bị `null` thì giữ `null`; tầng tính điểm có thể xử lý như chưa xác minh.
    - Nếu bài viết lỗi cú pháp $\rightarrow$ định tuyến sang Kafka `dead_letter`.

---

### 2.2. Thành Phần 2: Lớp Trung Chuyển Dữ Liệu (Messaging Layer)
- **Thành phần hạ tầng:** Apache Kafka chạy ở chế độ KRaft
- **Công nghệ:** Apache Kafka 7.5.0 (`confluentinc/cp-kafka:7.5.0`) chạy kết hợp broker/controller (KRaft, không sử dụng ZooKeeper), cùng `SQLiteSpool` ở tầng producer để lưu đệm khi broker tạm gián đoạn.
- **Vai trò:**
  - Đóng vai trò là vùng đệm chịu tải (Buffer) ngăn chặn hiện tượng nghẽn mạng khi lượng bài viết tăng đột biến trong đợt cao điểm truyền thông.
  - Phân vùng theo khóa `post_id` (`KAFKA_PARTITION_KEY = post_id`): Đảm bảo các lần cào lại tương tác của cùng một bài viết luôn rơi vào cùng một Partition, giữ vững thứ tự thời gian.
  - Lưu giữ lịch sử 7 ngày trên topic `raw_mentions` cho phép phát lại (Replay) dữ liệu để kiểm thử ngược (Back-testing) khi điều chỉnh tham số mô hình hoặc cập nhật logic tính điểm.

---

### 2.3. Thành Phần 3: Lớp Tiền Xử Lý & Liên Kết Thực Thể (Preprocessing & Entity Linking)
- **Thành phần:** Bộ nhận diện và liên kết thương hiệu đa ngữ
- **Các module thành phần:**

#### a. Chuẩn Hóa Văn Bản (`TextNormalizer`)
- Chuẩn hóa mã Unicode sang dạng dựng sẵn chuẩn **NFC**.
- Làm sạch URL và Email nhưng vẫn giữ lại tên miền liên quan đến thương hiệu (`vinfastauto.com`, `shopee.vn`).
- Phân rã Hashtag CamelCase: chuyển đổi ví dụ `#ShopeeLuaDao` thành `Shopee Lừa Đảo`.
- Rút gọn ký tự lặp cảm xúc (ví dụ: *quáaaaa* $\rightarrow$ *quáa*, *?????* $\rightarrow$ *?*).
- Ánh xạ bảng từ lóng và viết tắt mạng (Teencode Dictionary) tiếng Việt (*ko, k, khong* $\rightarrow$ *không*; *dc, đc* $\rightarrow$ *được*; *wa* $\rightarrow$ *quá*; *sp* $\rightarrow$ *sản phẩm*).

#### b. Bộ Sinh Ứng Viên 4 Tầng (`CandidateGenerator`)
Sinh danh sách ứng viên thương hiệu theo mô hình phân tầng hình phễu:
1. **Tier 1 - Metadata Matching:** Khớp trực tiếp qua tên miền URL (`domains`) của thương hiệu. Độ tin cậy tiên nghiệm: $1.0$.
2. **Tier 2 - Exact Matching (Aho-Corasick):** Sử dụng máy tự động Aho-Corasick quét đồng thời hàng nghìn biến thể tên thương hiệu, tên sản phẩm có dấu và không dấu trong thời gian $O(N)$ tuyến tính theo độ dài bài viết.
3. **Tier 3 - Fuzzy Matching (Levenshtein / RapidFuzz):** Bắt các lỗi gõ sai bàn phím telex (ví dụ: *vinfat*, *vinphat*, *shoppee*, *lazada express*).
4. **Tier 4 - Heuristic / NER:** Nhận diện thực thể có tiền tố tổ chức (*hãng*, *công ty*, *sàn*, *ứng dụng*).

#### c. Khử Nhập Nhằng Ngữ Cảnh (`EntityDisambiguator`)
- Giải quyết hiện tượng từ viết tắt đa nghĩa (Ambiguous Acronyms). Ví dụ: từ khóa `VF` có thể là *VinFast* hoặc là *Voice of Friends*, từ `BE` có thể là *hãng xe Be* hoặc động từ tiếng Anh *be*.
- Cơ chế kiểm tra từ khóa ngữ cảnh (Contextual Cues): Quét trong cửa sổ $\pm 80$ ký tự xung quanh vị trí xuất hiện của từ viết tắt. Chỉ xác nhận khi tìm thấy các từ khóa nghiệp vụ trong danh bạ thương hiệu được giám sát.
- Phân ngưỡng quyết định:
  - $\text{link\_confidence} \ge 0.80$: **Tự động liên kết (Auto-linked)** $\rightarrow$ đưa vào luồng chấm điểm.
  - $0.50 \le \text{link\_confidence} < 0.80$: **Hàng đợi kiểm tra (Review Queue)**.
  - $\text{link\_confidence} < 0.50$: **Hủy bỏ (Discarded)** $\rightarrow$ loại trừ khỏi luồng NLP.

#### d. Định Dạng Phụ Thuộc Mục Tiêu (`TargetSentimentFormatter`)
- Khi một bài viết nhắc tới nhiều thương hiệu (ví dụ: bài so sánh giá cước giữa *Grab* và *Be*), hàm sẽ bọc thực thể mục tiêu trong cặp thẻ đánh dấu đặc biệt `[E] Tên Thương Hiệu [/E]`.
- Tách bài viết thành nhiều bản ghi độc lập, gán vai trò:
  - `primary`: Thương hiệu chính được nói tới nhiều nhất.
  - `competitor`: Thương hiệu đối thủ được đem ra so sánh.

---

### 2.4. Thành Phần 4: Lớp Suy Luận NLP & Mô Hình Học Sâu (NLP & Inference Engine)
- **Quy trình huấn luyện:** Tinh chỉnh mô hình phân loại đa nhiệm 2 pha
- **Kiến trúc mô hình cốt lõi:** Multi-Task XLM-RoBERTa (backbone `xlm-roberta-base`, 278 triệu tham số, từ điển 250.000 subwords).
- **Quy trình huấn luyện 2 pha (Two-Phase Training):**
  - **Pha A (Đa ngôn ngữ công khai):** Tiền huấn luyện đa nhiệm xoay tua trên các bộ ngữ liệu lớn: Tiếng Việt (UIT-VSFC, UIT-VSMEC, UIT-VISFD) và Tiếng Anh (TweetEval, GoEmotions). Áp dụng kỹ thuật lấy mẫu cân bằng nhiệt độ ($T = 2.0$) để ngôn ngữ nhiều dữ liệu không lấn át tiếng Việt.
  - **Pha B (Miền doanh nghiệp):** Tinh chỉnh 4 đầu phân loại sentiment, emotion, crisis type và spam trên tập dữ liệu bài viết gán nhãn doanh nghiệp với tốc độ học phân tầng (Backbone: $5 \times 10^{-6}$, 4 Heads: $2 \times 10^{-4}$).

```mermaid
flowchart TD
    INPUT["Văn bản đã bọc nhãn:<br/>... [E] VinFast [/E] lỗi trạm sạc ..."] --> BACKBONE["Shared Encoder:<br/>XLM-RoBERTa Base (278M params)"]
    BACKBONE --> H1["Head 1: Sentiment<br/>(3 lớp: neg, neu, pos)"]
    BACKBONE --> H2["Head 2: Emotion<br/>(7 nhãn đa nhãn)"]
    BACKBONE --> H3["Head 3: Crisis Type<br/>(12 nhãn Taxonomy đa gán)"]
    BACKBONE --> H4["Head 4: Spam<br/>(1 logit nhị phân)"]
    
    H1 --> CAL1["Isotonic Calibrator<br/>(neg_prob, ECE <= 0.05)"]
    H2 --> EMO1["Emotion probabilities<br/>(anger_prob, disgust_prob, ...)"]
    H3 --> MAP1["Mapping Bảng Trọng Số<br/>(severity_topic: 0.0 -> 1.0)"]
    H4 --> CAL2["Isotonic Calibrator<br/>(spam_prob)"]
```

`severity_topic` là trọng số suy ra từ đầu `crisis_type` đa nhãn theo taxonomy bên dưới, không phải đầu phân loại severity của XLM-RoBERTa.

#### Taxonomy 12 Loại Khủng Hoảng Doanh Nghiệp:
| Loại khủng hoảng (`crisis_type`) | Dấu hiệu đặc trưng | Trọng số `severity_topic` |
|:---|:---|:---:|
| `product_safety` | Ngộ độc, dị ứng, cháy nổ xe điện, thu hồi sản phẩm, nhập viện | **1.0** |
| `fraud` | Lừa đảo, gian lận, chiếm đoạt tiền, không hoàn tiền | **1.0** |
| `data_breach` | Rò rỉ dữ liệu, bị tin tặc tấn công (hacked), lộ thông tin cá nhân | **1.0** |
| `legal` | Thanh tra, cơ quan chức năng điều tra, khởi kiện, xử phạt hành chính | **0.9** |
| `executive_scandal` | Bê bối lãnh đạo cấp cao, phát ngôn sốc, bóc phốt nội bộ | **0.9** |
| `discrimination` | Phân biệt đối xử, kỳ thị giới tính/vùng miền, xúc phạm khách hàng | **0.8** |
| `ethics_env` | Xả thải ô nhiễm môi trường, bóc lột lao động, tẩy chay đạo đức | **0.7** |
| `operational` | Sập hệ thống server, app ngưng hoạt động, lỗi nạp/thanh toán hàng loạt | **0.6** |
| `product_quality` | Hàng lỗi kỹ thuật, hỏng hóc nhanh, hàng giả, hàng nhái | **0.5** |
| `customer_service` | Thái độ nhân viên khiếm nhã, từ chối hoặc chậm trễ giải quyết bảo hành | **0.4** |
| `pricing` | Tăng giá vô lý, cước phí ẩn, chính sách giá gây bất lợi cho người dùng | **0.3** |
| `other` | Thảo luận thông thường, cập nhật tính năng, sự kiện, giải đấu | **0.0** |

#### Quy tắc đa nhãn sang `severity_topic`

Đầu `crisis_type` gồm 12 logit độc lập. Sau sigmoid, xác suất của nhãn $k$ là $p_k$. Nhãn chỉ được kích hoạt khi $p_k \ge T_k$; các ngưỡng được hiệu chỉnh trên tập validation và lưu theo phiên bản mô hình.

- Với các nhãn thông thường, dùng ngưỡng $T_{default}$.
- Với `product_safety`, `fraud`, `data_breach` và `legal`, dùng ngưỡng $T_{sensitive} < T_{default}$ để ưu tiên recall cho nhóm rủi ro cao.
- Giá trị mặc định trong code là $T_{default} = 0.50$ và $T_{sensitive} = 0.35$, có thể ghi đè bằng `CRISIS_THRESHOLD_DEFAULT` / `CRISIS_THRESHOLD_SENSITIVE`. Artifact Phase-B hiện **không lưu ngưỡng đã hiệu chỉnh**, nên mỗi lần thay checkpoint phải hiệu chỉnh lại trên tập validation.
- Trường `crisis_type` lưu các nhãn đã kích hoạt cùng xác suất của chúng. Nếu không có nhãn nào được kích hoạt, tập nhãn là rỗng.
- `severity_topic` được tính sau khi kích hoạt nhãn, theo công thức:

$$\text{severity\_topic} = \max\left(\{w_k \mid p_k \ge T_k\} \cup \{0\}\right)$$

Trong đó $w_k$ là trọng số taxonomy trong bảng. Vì vậy nhãn `other` có thể được lưu để giải thích kết quả, nhưng luôn đóng góp $0$ vào `severity_topic` và CRS.

#### Đóng gói & Tối ưu hóa ONNX int8:
Mô hình sau khi huấn luyện được xuất sang định dạng **ONNX** và áp dụng kỹ thuật lượng tử hóa động (**Dynamic Quantization int8**):
- Dung lượng file giảm $75\%$ (từ $\sim 1.1\text{GB}$ xuống còn $\sim 280\text{MB}$).
- Tốc độ suy luận trên CPU đạt $20 - 30\text{ms}$/mẫu, cho phép một Spark Executor xử lý mượt mà hàng trăm bài viết trong một micro-batch dưới $15\text{s}$.

---

### 2.5. Thành Phần 5: Lớp Xử Lý Luồng & Đánh Giá Rủi Ro (Stream Processing & Scoring)
- **Công nghệ:** PySpark Structured Streaming với cơ chế `trigger(processingTime='15 seconds')`.
- **Nhiệm vụ:**
  - Nhận luồng thông điệp từ Kafka `raw_mentions`.
  - Phân tán dữ liệu tới các Executor bằng hàm `mapInPandas` để nạp mô hình ONNX Runtime int8 một lần duy nhất vào bộ nhớ tiến trình (Worker process memory), tránh overhead nạp lại mô hình.
  - Tính toán điểm $CRS$ cho từng bài viết đơn lẻ ($100 \cdot (0.40\,C + 0.25\,S + 0.35\,P)$, kèm `velocity`/`acceleration` từ `engagement_snapshots`) rồi kiểm tra các quy tắc Cổng (Gating) và Sàn (Hard Floor).
  - Khử trùng lặp nội dung chiến dịch (Bot Campaign) bằng thuật toán băm MinHash LSH (`src/processing/duplicate_detector.py`): nếu phát hiện nhiều bài giống nhau trên $70\%$ (trong cùng micro-batch hoặc đối chiếu `raw_posts` gần đây) thì gắn cờ `is_duplicate = True` và gán `cluster_id` chung để gom cụm và lọc trên dashboard.
  - Tổng hợp cửa sổ trượt (`5m`, `15m`, `60m`, `24h`) theo `brand_metrics`, đối chiếu baseline 14 ngày để tính $BCI$ và `is_anomaly`, đồng thời đánh giá máy trạng thái cảnh báo (`src/alerts/dispatcher.py`) với anti-flapping cooldown.

---

### 2.6. Thành Phần 6: Lớp Lưu Trữ & Quản Lý Dữ Liệu (Storage Layer)
- **Hạ tầng:** TimescaleDB kết hợp PostgreSQL 15+.
- **Đặc tính kỹ thuật:**
  - **Hypertables:** Tự động chia nhỏ bảng `posts_scored` và `engagement_snapshots` thành các chunk 1 ngày; bảng `brand_metrics` thành chunk 7 ngày. Giúp thao tác chèn (Write) và truy vấn phạm vi thời gian (Time-range Query) của Streamlit Dashboard luôn duy trì tốc độ cao ngay cả khi dữ liệu lên tới hàng chục triệu bản ghi.
  - **Compression Policy:** Sau 7 ngày, các chunk của `posts_scored` được nén theo cột phân đoạn `brand_id`, giảm tiêu thụ dung lượng đĩa cứng.
  - **Data Access Objects (DAO):** Module cung cấp các lớp truy xuất dữ liệu an toàn, chống SQL Injection:
    - `BrandRegistryRepository`: Quản lý danh mục thương hiệu, kiểm tra phiên bản danh mục (`get_catalog_version`) cho cơ chế hot-reload theo TTL.
    - `BrandCandidateRepository`: Lưu và cập nhật ứng viên thương hiệu mới trong bảng `brand_candidates`.
    - `RawPostsRepository`: Thao tác ghi nhận bài viết thô (Upsert an toàn).
    - `PostsScoredRepository`: Ghi nhận kết quả chấm điểm NLP và trích xuất top bài viết rủi ro cao.
    - `BrandMetricsRepository`: Lưu trữ chỉ số cửa sổ trượt và truy vấn lịch sử $BCI$.
    - `AlertsRepository`: Quản lý vòng đời cảnh báo, ghi nhận phản hồi từ chuyên viên trực.

---

### 2.7. Thành Phần 7: Lớp Trực Quan Hóa & Cảnh Báo (Serving & Alerting Layer)
- **Trực quan hóa trên Streamlit Dashboard (`src/dashboard/app.py`):**
  1. **Đồng hồ đo BCI hiện tại (Gauge Panel):** Hiển thị trực quan chỉ số nguy cơ của thương hiệu theo mã màu tương ứng 5 cấp độ (Xanh lá $0 - 24$, Vàng $25 - 49$, Cam $50 - 69$, Đỏ $70 - 84$, Tím $85 - 100$).
  2. **Biểu đồ chuỗi thời gian BCI (Time Series):** Thể hiện đà leo thang hoặc hạ nhiệt của cuộc khủng hoảng trong 24 giờ qua kèm các đường ngưỡng cảnh báo.
  3. **Biểu đồ hai trục Khối lượng & Tỷ lệ tiêu cực:** Phân biệt rõ sự kiện tăng thảo luận tự nhiên (ví dụ khuyến mãi) với đợt bùng phát khủng hoảng tiêu cực.
  4. **Bảng bài viết rủi ro cao nhất (High-risk Posts Table):** Danh sách bài có $CRS \ge 70$ kèm đường dẫn URL bấm được, tên tác giả, trạng thái tích xanh và số lượng tương tác.
  5. **Biểu đồ nguyên nhân (Crisis Type Breakdown):** Biểu đồ cột phân loại các vấn đề bức xúc hàng đầu (lỗi sản phẩm, lừa đảo, thái độ phục vụ...).
  6. **Độ trễ hệ thống (Pipeline Lag Stat):** Giám sát hiệu năng $\text{scored\_at} - \text{scraped\_at}$ đảm bảo duy trì dưới $60\text{s}$.
- **Hệ thống cảnh báo đa kênh (Notification Webhooks):**
  - Khi $BCI \ge 50$ hoặc xuất hiện bài viết sàn rủi ro cao ($CRS \ge 70$), dịch vụ Dispatcher tiêu thụ thông điệp từ Kafka topic `alerts` và gửi tin nhắn tức thì qua Telegram Bot API, Slack Webhook hoặc PagerDuty SMS theo đúng ma trận SLA.

---

### 2.8. Thành Phần 8: Mở Rộng Ngoại Tuyến & Vòng Phản Hồi (Offline Intelligence & Feedback Loop)
- **Nguyên tắc hoạt động:**
  - Mô hình ngôn ngữ lớn (LLM như Gemini / GPT) **không nằm trong luồng xử lý trực tiếp** (Kafka $\rightarrow$ PySpark) nhằm bảo đảm độ trễ thời gian thực $\le 60\text{s}$ và tối ưu hóa chi phí token.
  - LLM chỉ được chạy ngoại tuyến (Batch Offline) trong các trường hợp:
    1. **Tự động tóm tắt nguyên nhân:** Định kỳ mỗi 15 phút, tiến trình nền đọc các cảnh báo mới phát sinh trong bảng `alerts`, nạp các bài viết có $CRS$ cao nhất cho LLM để tạo ra bản tóm tắt ngắn gọn (3 - 5 câu) về nguyên nhân cốt lõi và đề xuất hành động cho ban lãnh đạo.
    2. **Tự động phát hiện & thêm thương hiệu (NER + LLM — `src/enrichment/`):** Tầng 4 NER (`Davlan/xlm-roberta-base-ner-hrl`) ghi nhận các thực thể `ORG` chưa có trong danh mục (`UNKNOWN_ORG`) vào bảng `brand_candidates`. Tiến trình bất đồng bộ `src/enrichment/service.py` dùng `LLMBrandEnricher` (mặc định Gemini `gemini-3.5-flash-lite`, hỗ trợ OpenAI-compatible) để kiểm chứng thương hiệu, sinh metadata (`brand_id`, `canonical_name`, `aliases`, `products`, `domains`, `ambiguous_aliases`), khử trùng lặp/hạ cấp từ viết tắt ngắn ($\le 3$ ký tự) sang `ambiguous_aliases`, và tự động đăng ký vào `brand_registry` khi vượt ngưỡng tin cậy (hoặc chờ duyệt trên Streamlit Dashboard). Spark worker tự động hot-reload `brand_registry` theo chu kỳ `BRAND_REGISTRY_REFRESH_SECONDS` mà không tải lại mô hình NER.
    3. **Human-in-the-Loop Feedback:** Khi chuyên viên trực đánh giá cờ `feedback_correct = False` (báo động giả) trên Streamlit Dashboard, các mẫu này được tự động gắn nhãn lưu trữ để đưa vào đợt huấn luyện lại (Retraining) mô hình XLM-RoBERTa hàng tháng.
