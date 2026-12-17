# Kiến Trúc Dữ Liệu (Data Architecture)

> **Dự án:** Real-Time Reputation & Crisis Monitoring  
> **Phiên bản:** 1.0 (Production-Ready Architecture)  
> **Tài liệu liên quan:** Kiến trúc tổng thể | Các thành phần hệ thống

---

## 1. Vòng Đời Của Dữ Liệu (Data Lifecycle)

Dữ liệu trong hệ thống trải qua 5 giai đoạn vòng đời liên tục, từ khi phát sinh trên mạng xã hội cho đến khi được tổng hợp phục vụ phân tích báo cáo:

```mermaid
flowchart LR
    A["1. Thu Thập & Chuẩn Hóa<br/>(Raw Event)"] --> B["2. Làm Giàu & Đánh Giá<br/>(Enriched Post)"]
    B --> C["3. Cộng Gộp Thời Gian<br/>(Sliding Windows)"]
    C --> D["4. Lưu Trữ Nén<br/>(TimescaleDB Hypertables)"]
    D --> E["5. Lưu Trữ Dài Hạn & Xóa<br/>(Retention Policy)"]
```

1. **Thu thập & Chuẩn hóa (Ingestion):** Nhận JSON từ Apify Actor hoặc adapter crawler khác, chuẩn hóa schema mà không bịa giá trị cho dữ liệu thiếu, gán khóa Kafka theo `post_id` và đẩy vào topic `raw_mentions`. Giá trị thiếu `followers`/`verified` được giữ là `null`; bộ tính điểm áp dụng fallback nghiệp vụ khi cần.
2. **Làm giàu & Đánh giá (Enrichment):** PySpark Streaming làm sạch văn bản, chạy chuỗi liên kết thực thể (4-tier), gọi mô hình XLM-RoBERTa ONNX để gán nhãn đa nhiệm, tính toán $CRS$ của từng bài viết.
3. **Cộng gộp thời gian (Sliding Windows):** Nhóm các bài viết theo cửa sổ trượt (5m, 15m, 60m, 24h) cho từng thương hiệu, phát hiện đột biến so với đường cơ sở 14 ngày và tính chỉ số $BCI$.
4. **Lưu trữ nén (Storage):** Ghi nhận vào TimescaleDB. Sau 7 ngày, hệ thống tự động kích hoạt thuật toán nén cột theo `brand_id` nhằm giảm tải tài nguyên I/O đĩa cứng.
5. **Lưu trữ dài hạn & Xóa (Retention):** Dữ liệu chi tiết tương tác thô (`engagement_snapshots`) tự động xóa sau 30 ngày; các bài viết đã phân loại (`posts_scored`) được lưu trữ 90 ngày phục vụ huấn luyện lại; chỉ số tổng hợp (`brand_metrics`) được lưu trữ vĩnh viễn.

---

## 2. Đặc Tả Kafka Topics & Message Schemas

Hệ thống sử dụng Apache Kafka làm trung tâm phân phối dữ liệu với 3 topic chuyên biệt:

| Topic | Partition Key | Mục đích | Thời gian lưu trữ (Retention) |
|:---|:---|:---|:---|
| `raw_mentions` | `post_id` | Chứa toàn bộ các bài viết thô đã chuẩn hóa từ crawlers | 7 ngày |
| `alerts` | `brand_id` | Chứa các sự kiện cảnh báo khủng hoảng cấp độ 1 $\rightarrow$ 4 | 30 ngày |
| `dead_letter` | `post_id` | Chứa các bản ghi lỗi định dạng, lỗi parse JSON | 14 ngày |

### 2.1. Cấu trúc Message của Topic `raw_mentions`

Message được tuần tự hóa dưới định dạng UTF-8 JSON:

```json
{
  "post_id": "fb_1020304050607080",
  "platform": "facebook",
  "url": "https://www.facebook.com/groups/reviewoto/posts/1020304050607080/",
  "text": "Xe điện VF3 của VinFast vừa lấy về đã báo lỗi pin liên tục, trạm sạc lại quá tải #VinFast #VF3",
  "author_id": "usr_998877",
  "author_name": "Nguyen Van A",
  "followers": 15000,
  "verified": false,
  "likes": 420,
  "comments": 156,
  "shares": 89,
  "lang": "vi",
  "created_at": "2026-11-29T14:30:00Z",
  "scraped_at": "2026-11-29T14:32:15Z",
  "is_truncated": false,
  "source": { "adapter": "apify-facebook", "record_id": "1020304050607080" }
}
```

The ingestion service preserves the fields above and adds `source.adapter` and `source.record_id` for crawler provenance. Missing `followers` and `verified` remain `null`; downstream scoring applies its documented fallback. Invalid source records are routed to `dead_letter`.

*Quy tắc xử lý giá trị khuyết:*
- `followers`: Nếu `null` $\rightarrow$ gán mặc định `null` (khi tính điểm sẽ fallback thành `author_reach = 0.2`, tương đương 150 người theo dõi).
- `verified`: Nếu `null` thì giữ `null`; tầng tính điểm có thể coi là chưa xác minh.
- `likes`, `comments`, `shares`: Nếu `null` $\rightarrow$ gán mặc định `0`.

---

## 3. Thiết Kế Cơ Sở Dữ Liệu Quan Hệ (TimescaleDB / PostgreSQL)

Cơ sở dữ liệu được thiết kế tối ưu hóa cho dữ liệu chuỗi thời gian (Time-series) kết hợp quan hệ danh mục, tương thích với cả PostgreSQL 15+ thông thường và TimescaleDB (khi có extension).

### 3.1. Sơ Đồ Quan Hệ Thực Thể (Entity-Relationship Diagram)

```mermaid
erDiagram
    brand_registry ||--o{ post_entities : "links"
    brand_registry ||--o{ posts_scored : "monitors"
    brand_registry ||--o{ brand_metrics : "aggregates"
    brand_registry ||--o{ alerts : "triggers"
    brand_candidates }o--o| brand_registry : "registers_into"
    raw_posts ||--o{ post_entities : "extracted_from"
    raw_posts ||--o{ posts_scored : "extracted_from"
    raw_posts ||--o{ engagement_snapshots : "tracks"

    brand_registry {
        string brand_id PK
        string canonical_name
        jsonb aliases
        jsonb products
        jsonb domains
        jsonb ambiguous_aliases
        jsonb target_languages
        text description
        boolean is_active
        timestamptz created_at
        timestamptz updated_at
    }

    brand_candidates {
        string normalized_name PK
        string display_name
        int mention_count
        int distinct_posts
        jsonb sample_post_ids
        jsonb sample_contexts
        string status
        string llm_model
        float enrichment_confidence
        jsonb enriched_payload
        string registered_brand_id FK
        text rejection_reason
        timestamptz first_seen_at
        timestamptz last_seen_at
        timestamptz enriched_at
    }

    raw_posts {
        string post_id PK
        string platform
        text url
        text text
        text clean_text
        string author_id
        string author_name
        string lang
        timestamptz created_at
        timestamptz scraped_at
        boolean is_truncated
    }

    post_entities {
        string post_id PK,FK
        string brand_id PK,FK
        string canonical_name
        string role
        text target_text
        real link_confidence
        boolean is_multi_brand
        jsonb all_mentioned_brands
        jsonb entity_details
        timestamptz linked_at
    }

    posts_scored {
        string post_id PK,FK
        string brand_id PK,FK
        timestamptz created_at PK
        timestamptz scored_at
        string lang
        string platform
        text url
        string role
        real link_confidence
        real neg_prob
        real anger_prob
        real disgust_prob
        string sentiment_label
        jsonb topics
        jsonb crisis_type
        real severity_topic
        real spam_prob
        boolean is_duplicate
        string cluster_id
        real crs
        jsonb sentiment_probs
        jsonb emotion_probs
        jsonb crisis_probs
        string model_version
        boolean is_high_risk
    }

    engagement_snapshots {
        string post_id PK,FK
        timestamptz scraped_at PK
        int likes
        int comments
        int shares
        int followers
        boolean verified
        real velocity
        real acceleration
    }

    brand_metrics {
        string brand_id PK,FK
        timestamptz window_start PK
        string window_size PK
        timestamptz window_end
        int volume
        real neg_share
        int n_high
        real max_crs
        real p90_crs
        int unique_authors
        int platform_count
        real bci
        int level
        real anomaly_score
        boolean is_anomaly
        timestamptz created_at
    }

    alerts {
        uuid alert_id PK
        string brand_id FK
        int level
        real bci
        string top_crisis_type
        jsonb top_post_ids
        text summary
        string status
        timestamptz created_at
        timestamptz acknowledged_at
        string acknowledged_by
        boolean feedback_correct
        text feedback_notes
    }
```

### 3.2. Chi Tiết Các Bảng Trong Cơ Sở Dữ Liệu

#### 1. `brand_registry` (Danh Mục Thương Hiệu Được Giám Sát)
Lưu trữ danh bạ cấu hình của tất cả thương hiệu theo dõi, được phát sóng (broadcast) định kỳ vào bộ nhớ của PySpark Streaming.
- **Khóa chính:** `brand_id` (ví dụ: `vinfast`, `shopee`, `lazada`, `grab`).
- **Trường chính:** `canonical_name`, `aliases` (danh sách tên gọi phụ), `products` (danh mục sản phẩm con), `ambiguous_aliases` (từ viết tắt nhập nhằng kèm bộ gợi ý ngữ cảnh `contextual_cues`), `target_languages`.

#### 2. `raw_posts` (Lưu Trữ Văn Bản Gốc Của Bài Viết)
Lưu trữ duy nhất một bản ghi bài viết gốc cho mỗi `post_id`, tránh nhân đôi dữ liệu văn bản khi bài viết nhắc tới nhiều thương hiệu khác nhau.
- **Khóa chính:** `post_id`.
- **Trường chính:** `platform`, `url`, `text`, `clean_text`, `author_id`, `created_at`, `scraped_at`.

#### 3. `post_entities` (Kết Quả Liên Kết Thực Thể Theo Thương Hiệu)
Lưu riêng chi tiết nhận diện thương hiệu (`role`, `target_text`, `link_confidence`, `is_multi_brand`, `entity_details`) cho từng cặp `(post_id, brand_id)` tham chiếu tới `raw_posts` và `brand_registry`.

#### 4. `posts_scored` (Kết Quả Phân Tích NLP & Điểm Rủi Ro Khủng Hoảng)
Là bảng chuỗi thời gian cốt lõi (Hypertable chia chunk theo ngày trên cột `created_at`). Mỗi bài viết có thể có nhiều bản ghi trong bảng này nếu nhắc tới nhiều thương hiệu với vai trò khác nhau (`primary`, `competitor`, `secondary`).
- **Khóa chính kết hợp:** `(post_id, brand_id, created_at)`.
- **Trường tín hiệu NLP:** `neg_prob`, `anger_prob`, `disgust_prob`, `sentiment_label`, `topics`, `crisis_type`, `severity_topic`, `spam_prob`, `sentiment_probs`, `emotion_probs`, `crisis_probs`, `model_version`, `is_duplicate`, `cluster_id`.
- **Trường rủi ro:** `crs` (Crisis Risk Score 0..100), `is_high_risk` (cột ảo tự sinh `crs >= 70.0`).

#### 5. `engagement_snapshots` (Lịch Sử Tương Tác Của Bài Viết)
Lưu vết mức độ tương tác theo thời gian phục vụ tính toán tốc độ tăng trưởng ($v_t$) và gia tốc lan truyền ($a_t$). Tự động xóa sau 30 ngày.
- **Khóa chính:** `(post_id, scraped_at)`.
- **Trường đo lường:** `likes`, `comments`, `shares`, `followers`, `verified`, `velocity`, `acceleration`.

#### 6. `brand_metrics` (Chỉ Số Cộng Gộp Cấp Thương Hiệu)
Lưu trữ các chỉ số thống kê tổng hợp theo cửa sổ trượt (Hypertable chia chunk 7 ngày theo `window_start`).
- **Khóa chính:** `(brand_id, window_start, window_size)`. Trong đó `window_size` gồm: `5m`, `15m`, `60m`, `24h`.
- **Trường thống kê:** `volume`, `neg_share` (tỉ lệ bài tiêu cực), `n_high` (số bài có $CRS \ge 70$), `max_crs`, `p90_crs`, `unique_authors`, `platform_count`, `bci` (0..100), `level` (0..4), `is_anomaly`.

#### 7. `alerts` (Nhật Ký Cảnh Báo & Phản Hồi Chuyên Viên)
Lưu vết sự kiện cảnh báo đã phát sinh, phục vụ gửi thông báo và thu thập phản hồi của con người (Feedback Loop).
- **Khóa chính:** `alert_id` (UUID).
- **Trường quản trị:** `brand_id`, `level`, `bci`, `top_crisis_type`, `top_post_ids` (JSON danh sách bài viết tiêu biểu), `summary` (tóm tắt từ LLM), `status` (`open`, `acknowledged`, `resolved`, `false_alarm`), `feedback_correct`.

#### Bảng 7: `brand_candidates` (Ứng viên thương hiệu mới từ NER + LLM — `05_brand_enrichment.sql`)
- **Khóa chính:** `normalized_name` (tên thực thể `ORG` đã chuẩn hoá chữ thường).
- **Chức năng:** Lưu hàng đợi các tổ chức chưa có trong `brand_registry` do tầng 4 NER (`UNKNOWN_ORG`) phát hiện trong luồng Spark, kèm bộ đếm `mention_count`, `distinct_posts`, mẫu ngữ cảnh `sample_contexts` (tối đa 5 câu) và kết quả làm giàu từ LLM (`llm_model`, `enrichment_confidence`, `enriched_payload`).
- **Vòng đời trạng thái (`status`):** `discovered` $\rightarrow$ `enriched` (chờ duyệt) hoặc `auto_registered` (tự động upsert vào `brand_registry` khi đạt ngưỡng tin cậy) / `approved` (chuyên viên duyệt trên Streamlit hoặc CLI) / `rejected` (không phải thương hiệu hoặc trùng thương hiệu đã có).

---

## 4. Bộ Tín Hiệu Chuẩn Hóa Apify API

Mọi tín hiệu đầu vào đều được chuẩn hóa về miền giá trị $[0, 1]$ trước khi nạp vào các mô hình tính điểm:

### 4.1. Tín hiệu nội dung văn bản ($C$)
Trích xuất hoàn toàn tự động từ mô hình XLM-RoBERTa đa nhiệm:

| Tín hiệu | Khoảng giá trị | Nguồn trích xuất & Ý nghĩa |
|:---|:---:|:---|
| `neg_prob` | $[0, 1]$ | Xác suất sắc thái tiêu cực nhắm vào thực thể, đã hiệu chỉnh qua Isotonic Regression. |
| `anger_prob` | $[0, 1]$ | Xác suất cảm xúc giận dữ (Anger). |
| `disgust_prob` | $[0, 1]$ | Xác suất cảm xúc ghê tởm/bất bình (Disgust). |
| `severity_topic` | $[0, 1]$ | Giá trị lớn nhất trong các trọng số taxonomy của nhãn `crisis_type` đã vượt ngưỡng kích hoạt; bằng `0` khi không có nhãn nào được kích hoạt. |
| `spam_prob` | $[0, 1]$ | Xác suất tin rác, quảng cáo, seeding hoặc nội dung không liên quan. |

### 4.2. Tín hiệu ảnh hưởng nguồn ($S$)
Đánh giá mức độ uy tín và tầm ảnh hưởng của tác giả dựa trên thông tin trả về từ Apify:

$$\text{author\_reach} = \min\left(1,\; \frac{\log_{10}(\text{followers} + 1)}{6}\right)$$

- Đạt điểm tối đa $1.0$ khi số lượng người theo dõi đạt $1.000.000$.
- Nếu `followers` là `null` (ví dụ bài đăng ẩn danh trong Facebook Group), tự động gán mặc định $\text{author\_reach} = 0.2$ (tương đương $\sim 150$ người theo dõi).
- `verified`: Giá trị nhị phân $1.0$ nếu tài khoản có tích xanh/xác thực, ngược lại là $0.0$.

### 4.3. Tín hiệu lan truyền & Tăng trưởng ($P$)
Sử dụng tổng tương tác thô $E$ có trọng số ưu tiên lượt chia sẻ:

$$E = \text{likes} + 2 \cdot \text{comments} + 3 \cdot \text{shares}$$

- `engagement_norm`: Chuẩn hóa phân vị (percentile) của $E$ trong phân phối 14 ngày của thương hiệu.
- `velocity_norm`: Tốc độ tăng trưởng tương tác $v_t = \frac{\Delta E}{\Delta t}$ giữa hai lần quét Apify liên tiếp, chuẩn hóa theo phân vị 14 ngày.
- `acceleration_norm`: Gia tốc bùng nổ $a_t = \max(0, v_t - v_{t-1})$, chuẩn hóa theo phân vị 14 ngày.

---

## 5. Mô Hình Toán Học Đánh Giá Nguy Cơ Khủng Hoảng

Hệ thống phân định rõ hai tầng đánh giá: **Cấp bài viết đơn lẻ ($CRS$)** và **Cấp thương hiệu tổng hợp ($BCI$)**.

### 5.1. Điểm Rủi Ro Khủng Hoảng Bài Viết (Crisis Risk Score - $CRS$)

Điểm $CRS \in [0, 100]$ phản ánh mức độ nguy hiểm của một bài viết cụ thể. Mô hình cung cấp các xác suất sentiment, emotion, crisis type và spam; `severity_topic` là trọng số lớn nhất của các nhãn `crisis_type` có xác suất sigmoid vượt ngưỡng kích hoạt. Bốn nhãn nhạy cảm (`product_safety`, `fraud`, `data_breach`, `legal`) có ngưỡng thấp hơn các nhãn còn lại để ưu tiên recall. Đây không phải đầu phân loại severity:

$$CRS = \min\Big(100,\; 100 \cdot (0.40\,C + 0.25\,S + 0.35\,P)\Big)$$

Trong đó:
1. **Rủi ro nội dung ($C$):**
   $$C = 0.50 \cdot \text{neg\_prob} + 0.20 \cdot \max(\text{anger\_prob},\, \text{disgust\_prob}) + 0.30 \cdot \text{severity\_topic}$$
2. **Ảnh hưởng nguồn ($S$):**
   $$S = 0.70 \cdot \text{author\_reach} + 0.30 \cdot \text{verified}$$
3. **Sức lan truyền ($P$):**
   $$P = 0.50 \cdot \text{velocity\_norm} + 0.25 \cdot \text{acceleration\_norm} + 0.25 \cdot \text{engagement\_norm}$$

*(Ghi chú: `spam_prob`, `is_duplicate`, và `cluster_id` vẫn được tính và lưu trong `posts_scored` để lọc/gom cụm trên dashboard và điều tra, không nhân trực tiếp vào công thức $CRS$.)*

#### Các Quy Tắc Cổng (Gating Rules) & Sàn Tín Hiệu (Hard Floor):
- **Cổng nội dung:** Nếu $\text{neg\_prob} < 0.30$, lập tức chặn trần $CRS \le 20$. Bài viết tích cực, quảng cáo hoặc trung tính dù có triệu lượt tương tác cũng tuyệt đối không bị coi là khủng hoảng.
- **Sàn cho nguồn uy tín gặp sự cố nghiêm trọng:** Nếu $\text{severity\_topic} \ge 0.9$, $\text{neg\_prob} \ge 0.75$, và $(\text{verified} = 1 \lor \text{author\_reach} \ge 0.8)$, hệ thống **ép sàn $CRS \ge 70$** (Mức Nghiêm trọng) để kích hoạt xử lý ngay lập tức mà không cần chờ bài viết tăng tương tác.

> Ghi chú triển khai: trong luồng Spark hiện tại (`src/scoring/propagation.py`, `src/processing/duplicate_detector.py`, `src/scoring/crs.py`), hệ thống lưu `engagement_snapshots` để tính `velocity` và `acceleration` giữa các lần thu thập. Khi bài viết mới chỉ có **1 snapshot** (`prior is None`), hệ thống ước lượng vận tốc ban đầu $v_0 = E / \max(\text{scraped\_at} - \text{created\_at},\; 15\text{ phút})$ (nếu `created_at < scraped_at`) và tái phân bổ trọng số $P = \frac{2}{3}\text{velocity\_norm} + \frac{1}{3}\text{engagement\_norm}$ (hoặc fallback $P = 0.75 \cdot \text{engagement\_norm}$ nếu không có `created_at` tin cậy). Các thành phần $P$ được chuẩn hoá theo phân vị 14 ngày khi có đủ từ 20 mẫu lịch sử trở lên và dùng log10 proxy ở giai đoạn cold-start; phát hiện trùng lặp nội dung qua MinHash/LSH (`is_duplicate`, `cluster_id`) với ngưỡng tương đồng mặc định `0.70`.

---

### 5.2. Chỉ Số Khủng Hoảng Cấp Thương Hiệu (Brand Crisis Index - $BCI$)

Điểm $BCI \in [0, 100]$ đo lường trạng thái nguy cơ toàn diện của thương hiệu trong cửa sổ trượt (mặc định cửa sổ 15 phút):

$$BCI = 100 \cdot \big(0.30\,A_{\text{vol}} + 0.25\,A_{\text{neg}} + 0.30\,A_{\text{crit}} + 0.15\,A_{\text{diff}}\big)$$

Các thành phần được cắt về miền $[0, 1]$:
- **Đột biến khối lượng thảo luận ($A_{\text{vol}}$):**
  $$A_{\text{vol}} = \text{clip}\left(\frac{\text{volume\_zscore}}{5},\, 0,\, 1\right)$$
  Với $\text{volume\_zscore} = \frac{V - \mu_{\text{vol}}}{\sigma_{\text{vol}}}$ so với đường cơ sở cùng khung giờ trong 14 ngày.
- **Gia tăng tỷ lệ tiêu cực ($A_{\text{neg}}$):**
  $$A_{\text{neg}} = \text{clip}\left(\frac{\widetilde{\text{neg\_share}} - \mu_{\text{neg}}}{3 \cdot \sigma_{\text{neg}}},\, 0,\, 1\right), \quad \widetilde{\text{neg\_share}} = \frac{V \cdot \text{neg\_share} + 3 \cdot \mu_{\text{neg}}}{V + 3}$$
  *(Làm mượt Laplace với trọng số tiên nghiệm $m=3$ giúp tránh 1 bài tiêu cực đơn lẻ có `neg_share = 1/1 = 100%` kích hoạt báo động giả.)*
- **Mức độ bài viết nguy hiểm nghiêm trọng ($A_{\text{crit}}$):**
  $$A_{\text{crit}} = \text{clip}\left(\frac{n\_\text{high}}{5} + 0.2 \cdot \mathbb{I}(\max(CRS) \ge 85),\, 0,\, 1\right)$$
  Với $n\_\text{high}$ là số lượng bài viết có $CRS \ge 70$ trong cửa sổ, và $\mathbb{I}(\cdot)$ là hàm chỉ thị bài viết khẩn cấp.
- **Độ phân tán đa kênh & Tác giả độc lập ($A_{\text{diff}}$):**
  $$A_{\text{diff}} = 0.5 \cdot \min\left(1,\, \frac{\text{platform\_count}}{4}\right) + 0.5 \cdot \min\left(1,\, \frac{\text{unique\_authors}}{20}\right)$$
  Giúp phân biệt giữa khủng hoảng thật sự lan rộng trên nhiều kênh với một nhóm nhỏ cố tình spam trên 1 hội nhóm Facebook.

---

## 6. Thang Mức Độ Cảnh Báo & Hành Động Ứng Phó (SLA)

Hệ thống thống nhất sử dụng thang đo 5 mức cho cả $CRS$ và $BCI$:

| Cấp độ | Điểm số | Trạng thái | Hành động đề xuất | Thời hạn phản hồi (SLA) | Kênh thông báo |
|:---:|:---:|:---|:---|:---:|:---|
| **0** | $0 - 24$ | **Bình thường (Normal)** | Theo dõi tự động, ghi nhận số liệu thống kê. | Không áp dụng | Streamlit Dashboard |
| **1** | $25 - 49$ | **Theo dõi (Watch)** | Đưa vào danh sách giám sát; chuyên viên kiểm tra khi giao ca. | Trong ngày làm việc | Dashboard, Email tổng hợp |
| **2** | $50 - 69$ | **Nguy cơ cao (Notice)** | Chuyên viên truyền thông vào xem chi tiết bài viết, chuẩn bị thông điệp phản hồi mẫu. | **60 phút** | Slack / Telegram kênh trực |
| **3** | $70 - 84$ | **Nghiêm trọng (Critical)** | Kích hoạt Đội phản ứng khủng hoảng; kiểm chứng tính xác thực sự việc; chuẩn bị thông cáo báo chí. | **15 phút** | Slack, Telegram, SMS người trực |
| **4** | $85 - 100$ | **Khẩn cấp (Emergency)** | Báo cáo khẩn Ban Lãnh đạo, Pháp chế, PR; phát thông cáo báo chí chính thức; tạm dừng chiến dịch quảng cáo. | **Ngay lập tức** | Gọi điện thoại tự động, tất cả kênh |

*Quy tắc chống cảnh báo nhấp nháy (Flapping):* Chỉ hạ cấp cảnh báo sau khi $BCI$ duy trì dưới ngưỡng tối thiểu liên tục trong **60 phút**.
