# Báo Cáo Phát Triển Hệ Thống
# Real-Time Reputation & Crisis Monitoring

> **Đề tài:** Hệ thống giám sát danh tiếng thương hiệu và phát hiện sớm khủng hoảng truyền thông theo thời gian thực
> **Phạm vi:** Thu thập dữ liệu mạng xã hội & báo chí → Xử lý luồng → Phân tích ngôn ngữ đa nhiệm → Chấm điểm rủi ro → Cảnh báo → Trực quan hóa
> **Thời điểm báo cáo:** 17/12/2026 — nhánh `master`

---

## Mục lục
1. [Bối cảnh & bài toán](#1-bối-cảnh--bài-toán)
2. [Mục tiêu & phạm vi](#2-mục-tiêu--phạm-vi)
3. [Kiến trúc tổng thể](#3-kiến-trúc-tổng-thể)
4. [Thiết kế các phân hệ](#4-thiết-kế-các-phân-hệ)
5. [Thiết kế dữ liệu](#5-thiết-kế-dữ-liệu)
6. [Mô hình đánh giá rủi ro](#6-mô-hình-đánh-giá-rủi-ro)
7. [Vòng đời mô hình ngôn ngữ](#7-vòng-đời-mô-hình-ngôn-ngữ)
8. [Triển khai & vận hành](#8-triển-khai--vận-hành)
9. [Độ tin cậy & khả năng chịu lỗi](#9-độ-tin-cậy--khả-năng-chịu-lỗi)
10. [Kết quả hiện trạng](#10-kết-quả-hiện-trạng)
11. [Quá trình phát triển & các quyết định thiết kế](#11-quá-trình-phát-triển--các-quyết-định-thiết-kế)
12. [Hạn chế & rủi ro](#12-hạn-chế--rủi-ro)
13. [Hướng phát triển](#13-hướng-phát-triển)

---

## 1. Bối cảnh & bài toán

Khủng hoảng truyền thông hiện nay thường bùng phát trên mạng xã hội chỉ trong vài giờ: một bài "bóc phốt" sản phẩm lỗi, một vụ lộ dữ liệu khách hàng hay một làn sóng kêu gọi tẩy chay có thể lan rộng trước khi bộ phận truyền thông của doanh nghiệp kịp nhận biết. Các cách theo dõi thủ công (đọc fanpage, tìm kiếm từ khóa định kỳ) có ba điểm yếu:

| Vấn đề | Hệ quả |
|:---|:---|
| **Chậm** — phát hiện theo giờ/ngày | Mất "thời gian vàng" để phản hồi |
| **Không phân biệt được mức độ** — mọi bài tiêu cực đều như nhau | Quá tải thông tin, bỏ sót bài nguy hiểm thực sự |
| **Không nhận diện đúng đối tượng** — bài nhắc nhiều thương hiệu, tên viết tắt, viết sai chính tả | Gán nhầm thương hiệu, cảnh báo giả |

Hệ thống được xây dựng để tự động hóa toàn bộ chuỗi: **thu thập → nhận diện thương hiệu → hiểu nội dung → đo mức độ nguy hiểm → cảnh báo đúng người, đúng lúc**.

---

## 2. Mục tiêu & phạm vi

### 2.1. Mục tiêu
- Thu thập liên tục các bài viết công khai nhắc tới danh sách thương hiệu được giám sát.
- Nhận diện chính xác thương hiệu được nhắc tới, kể cả khi viết tắt, viết sai, không dấu hoặc nhắc nhiều thương hiệu cùng lúc.
- Trích xuất các tín hiệu nội dung: sắc thái (sentiment), cảm xúc (emotion) và nhóm khủng hoảng (crisis taxonomy).
- Đánh giá rủi ro ở **hai tầng**: từng bài viết (**CRS**) và toàn thương hiệu (**BCI**).
- Phát hiện bất thường theo cửa sổ thời gian và phát cảnh báo có chống nhiễu.
- Cung cấp dashboard trực quan và cơ chế để chuyên viên phản hồi (Human-in-the-Loop).

### 2.2. Phạm vi
| Hạng mục | Trong phạm vi | Ngoài phạm vi |
|:---|:---|:---|
| Nền tảng | Facebook, Reddit, Threads, X/Twitter, báo chí/Google News | YouTube, TikTok (đã loại bỏ khỏi dự án) |
| Ngôn ngữ | Tiếng Việt (ưu tiên), tiếng Anh | Ngôn ngữ khác |
| Dữ liệu | Bài viết công khai | Tin nhắn riêng tư, nhóm kín |
| Thương hiệu | Danh mục mở rộng động qua bảng `brand_registry` (thêm/bớt thương hiệu không cần sửa mã nguồn hay huấn luyện lại mô hình) | Không giới hạn cố định |
| Mô hình | Suy luận trực tiếp trong luồng; huấn luyện ngoại tuyến | Huấn luyện trực tuyến |

---

## 3. Kiến trúc tổng thể

### 3.1. Sơ đồ kiến trúc

```mermaid
flowchart LR
    subgraph SRC["Nguồn dữ liệu"]
        A1["Apify Actor<br/>(Facebook)"]
        A2["Reddit .json<br/>+ Arctic Shift"]
        A3["File JSONL<br/>(crawler ngoài)"]
    end

    subgraph ING["Ingestion Service"]
        B1["Adapter & Chuẩn hóa"]
        B2["SQLite Spool"]
        B3["Lưu trữ JSONL"]
    end

    subgraph MQ["Apache Kafka"]
        C1["raw_mentions"]
        C2["dead_letter"]
        C3["alerts"]
    end

    subgraph SP["Spark Structured Streaming"]
        D1["Liên kết thực thể"]
        D2["Phân tích NLP ONNX"]
        D3["Đo sức lan truyền"]
        D4["CRS / BCI / Cảnh báo"]
    end

    subgraph DB["TimescaleDB / PostgreSQL"]
        E1[("Danh mục &<br/>Dữ liệu chuỗi thời gian")]
    end

    F1["Streamlit Dashboard"]
    G1["Webhook"]

    A1 --> B1
    A2 --> B1
    A3 --> B1
    B1 --> C1
    B1 -.->|lỗi| C2
    B1 -.->|Kafka down| B2
    B1 -.-> B3
    C1 --> D1 --> D2 --> D3 --> D4
    D4 --> E1
    D4 --> C3
    D4 --> G1
    E1 --> F1
    F1 -->|phản hồi| E1
```

### 3.2. Nguyên tắc kiến trúc
1. **Tách lớp thu thập khỏi lớp xử lý qua Kafka:** nguồn thu thập có thể chậm, lỗi, tăng đột biến mà không ảnh hưởng tới Spark; ngược lại Spark có thể dừng để nâng cấp mà không mất dữ liệu.
2. **Một hợp đồng dữ liệu duy nhất:** mọi nguồn đều chuẩn hóa về schema `raw_mentions`; thêm nguồn mới chỉ cần viết thêm adapter.
3. **LLM nằm ngoài luồng thời gian thực:** suy luận trong luồng dùng mô hình nhỏ đã lượng tử hóa (ONNX int8) để đảm bảo độ trễ và chi phí; LLM chỉ dùng ngoại tuyến (gán nhãn dữ liệu huấn luyện, sinh dữ liệu thử nghiệm, làm giàu danh mục thương hiệu).
4. **Cấu hình thay vì mã cứng:** nguồn thu thập (`configs/ingestion_sources.json`), danh mục thương hiệu (bảng `brand_registry`), ngưỡng và tham số (biến môi trường tập trung).
5. **Điểm số giải thích được:** CRS/BCI là tổ hợp tuyến tính có trọng số của các tín hiệu chuẩn hóa về [0, 1], kèm luật cổng/sàn rõ ràng.

### 3.3. Ngăn xếp công nghệ
| Lớp | Công nghệ | Lý do lựa chọn |
|:---|:---|:---|
| Thu thập | Python, Apify API, Reddit JSON | Apify xử lý chống bot & proxy; Reddit có API công khai |
| Hàng đợi | Apache Kafka 7.5 (KRaft) | Bền vững, phát lại được, phân vùng theo `post_id` |
| Xử lý luồng | PySpark 4.3 Structured Streaming | Micro-batch, checkpoint, `mapInPandas` để nạp mô hình một lần/worker |
| NLP | PhoBERT-base-v2 đa nhiệm (`pyvi`), ONNX Runtime int8 | Chuyên sâu tiếng Việt, nhẹ (129.4 MiB), chạy mượt trên CPU (~77–86 ms/mẫu) |
| Liên kết thực thể | Aho-Corasick, NER tiếng Việt (`NlpHUST/ner-vietnamese-electra-base`) | Nhanh, khử nhập nhằng ngữ cảnh, phát hiện tổ chức mới |
| Lưu trữ | TimescaleDB (PostgreSQL 15) | Hypertable cho chuỗi thời gian + quan hệ cho danh mục |
| Trực quan | Streamlit + Plotly | Thuần Python, tương tác ghi ngược (phản hồi cảnh báo) |
| Đóng gói | Docker Compose | Dựng toàn bộ hệ thống bằng một lệnh |
| CI | GitHub Actions (Python 3.11) | Tự động chạy unit test mỗi lần push |

---

## 4. Thiết kế các phân hệ

### 4.1. Phân hệ Thu thập (Ingestion)
- **Adapter có thể mở rộng:** `apify`, `reddit`, `jsonl`. Mỗi nguồn khai báo trong file JSON (tên, loại, nền tảng, chu kỳ, tham số actor, thư mục lưu trữ).
- **Truy vấn sinh từ danh mục thương hiệu:** với `use_brand_registry: true`, hệ thống đọc bảng `brand_registry` và chạy **tuần tự từng `canonical_name`** (`split_queries`), không gán cứng tên thương hiệu trong cấu hình. Ưu tiên kết quả tiếng Việt (`locations: Vietnam`).
- **Xoay vòng token Apify:** nhiều token, tự đánh dấu cạn hạn mức / tạm nghỉ khi bị giới hạn tốc độ, cảnh báo khi tất cả token cạn.
- **Reddit có dự phòng:** khi Reddit trả về 403/429 tự chuyển sang Arctic Shift API.
- **File JSONL có checkpoint offset:** đọc tiếp từ vị trí cũ, không gửi trùng khi khởi động lại.
- **Chạy liên tục và tuần tự:** chế độ `--once` cho thử nghiệm, chế độ vòng lặp cho vận hành.
- **Lưu trữ cục bộ (tùy chọn):** ghi bản sao JSONL (dạng thô hoặc đã chuẩn hóa) để phân tích lại hoặc huấn luyện.

### 4.2. Phân hệ Truyền tải (Messaging)
| Topic | Khóa phân vùng | Vai trò | Lưu giữ |
|:---|:---|:---|:---|
| `raw_mentions` | `post_id` | Bài viết đã chuẩn hóa | 7 ngày |
| `dead_letter` | `post_id` | Bản ghi lỗi định dạng / quá dài | 14 ngày |
| `alerts` | `brand_id` | Sự kiện cảnh báo | 30 ngày |

Phân vùng theo `post_id` đảm bảo các lần thu thập lại cùng một bài luôn vào cùng phân vùng, giữ đúng thứ tự thời gian để tính vận tốc lan truyền.

### 4.3. Phân hệ Nhận diện & Liên kết thương hiệu

```mermaid
flowchart TD
    T["Văn bản bài viết"] --> N["Chuẩn hóa<br/>Unicode NFC, teencode,<br/>tách hashtag, ký tự lặp"]
    N --> T1["Tầng 1: Khớp chính xác<br/>Aho-Corasick (có/không dấu)"]
    N --> T2["Tầng 2: NER / Heuristic<br/>tổ chức theo ngữ cảnh"]
    T1 --> D["Khử nhập nhằng<br/>từ khóa ngữ cảnh ±80 ký tự"]
    T2 --> D
    D -->|"≥ 0.70"| L["Tự động liên kết"]
    D -->|"< 0.70"| X["Loại bỏ"]
    L --> TS["Tách ngữ cảnh theo thương hiệu<br/>(bài đa thương hiệu)"]
```

- **Khử nhập nhằng:** các từ viết tắt đa nghĩa (`VF`, `Laz`, `Be`, `FF`, `PSN`, `Switch`, `RTX`) chỉ được chấp nhận khi xuất hiện từ khóa ngữ cảnh tương ứng trong danh mục.
- **Đánh dấu đối tượng mục tiêu:** với bài nhắc nhiều thương hiệu, hệ thống đánh dấu từng thương hiệu mục tiêu (`[E] ... [/E]`) và tách bản ghi riêng để mỗi thương hiệu có vai trò và điểm CRS riêng.
- **Quyết định thiết kế:** đã **loại bỏ hoàn toàn `brand_query`** (truy vấn dùng để cào) khỏi tầng liên kết — thương hiệu chỉ được xác định từ nội dung, tránh việc "cào bằng từ khóa X thì mặc định là thương hiệu X".

### 4.4. Phân hệ Phân tích ngôn ngữ
| Đầu ra | Loại | Ý nghĩa |
|:---|:---|:---|
| Sentiment | 3 lớp | tiêu cực / trung tính / tích cực, hiệu chỉnh xác suất bằng Isotonic |
| Emotion | 7 lớp | anger, disgust, fear, sadness, joy, surprise, neutral |
| Crisis type | 12 nhãn, đa nhãn | an toàn sản phẩm, lừa đảo, lộ dữ liệu, pháp lý, sự cố dịch vụ, CSKH, giá/cước, chất lượng, lao động, môi trường, đạo đức PR, tẩy chay |

**Ngưỡng kích hoạt khủng hoảng hai mức:** 4 nhãn nhạy cảm (`product_safety`, `fraud`, `data_breach`, `legal`) dùng ngưỡng thấp hơn (0.35 so với 0.50) để ưu tiên không bỏ sót.

### 4.5. Phân hệ Đo sức lan truyền
- Mỗi lần thu thập lại một bài tạo một **engagement snapshot**.
- Tổng tương tác có trọng số: **E = likes + 2·comments + 3·shares** (chia sẻ có sức lan rộng lớn nhất).
- **Vận tốc** = ΔE/Δt giữa hai snapshot; **gia tốc** = mức tăng vận tốc.
- **Trường hợp chỉ có 1 snapshot** (rất phổ biến): ước lượng vận tốc ban đầu v₀ = E / max(scraped_at − created_at, 15 phút) và phân bổ lại trọng số (bỏ thành phần gia tốc).
- Chuẩn hóa theo **phân vị 14 ngày** khi đủ ≥ 20 mẫu lịch sử; giai đoạn khởi động lạnh dùng thang log10.

### 4.6. Phân hệ Cảnh báo
- 5 cấp (0–4) dùng chung cho CRS và BCI; chỉ phát khi đạt `ALERT_MIN_LEVEL`.
- **Chống nhấp nháy:** chỉ hạ cấp sau khi BCI duy trì dưới ngưỡng liên tục; có thời gian chờ (`ALERT_COOLDOWN_MINUTES`).
- Kênh phát: bảng `alerts`, Kafka topic `alerts`, Webhook (Slack/Telegram).

### 4.7. Phân hệ Trực quan hóa (Streamlit)
- Bộ lọc: thương hiệu, khoảng thời gian, cửa sổ BCI, ngưỡng CRS, tự động làm mới.
- KPI: tổng bài đã chấm, bài rủi ro cao, CRS trung bình, tỷ lệ tiêu cực, BCI hiện tại, cảnh báo mở, độ trễ p95.
- Biểu đồ: diễn biến BCI, khối lượng & tỷ lệ tiêu cực, CRS theo thương hiệu, phân bố khủng hoảng và sắc thái.
- Bảng bài rủi ro cao có link gốc; biểu mẫu **Human-in-the-Loop** cập nhật trạng thái và đánh giá đúng/sai cho cảnh báo.
- **Quyết định thiết kế:** chuyển từ Grafana sang Streamlit để có được tương tác ghi ngược (phản hồi chuyên viên) và giữ toàn bộ hệ thống trong một ngôn ngữ (Python).

---

## 5. Thiết kế dữ liệu

### 5.1. Mô hình dữ liệu
```mermaid
erDiagram
    brand_registry ||--o{ post_entities : "liên kết"
    brand_registry ||--o{ posts_scored : "giám sát"
    brand_registry ||--o{ brand_metrics : "tổng hợp"
    brand_registry ||--o{ alerts : "phát sinh"
    raw_posts ||--o{ post_entities : "trích xuất"
    raw_posts ||--o{ posts_scored : "chấm điểm"
    raw_posts ||--o{ engagement_snapshots : "theo dõi"

    brand_registry {
        string brand_id PK
        string canonical_name
        jsonb aliases
        jsonb products
        jsonb ambiguous_aliases
    }
    raw_posts {
        string post_id PK
        string platform
        text text
        timestamptz created_at
    }
    posts_scored {
        string post_id PK
        string brand_id PK
        float crs
        jsonb crisis_type
        string sentiment_label
    }
    engagement_snapshots {
        string post_id
        timestamptz scraped_at
        int likes
        float velocity
    }
    brand_metrics {
        string brand_id
        timestamptz window_start
        string window_size
        float bci
        int level
    }
    alerts {
        uuid alert_id PK
        string brand_id
        int level
        string status
        bool feedback_correct
    }
```

### 5.2. Chính sách lưu trữ
| Bảng | Kiểu | Lưu giữ | Ghi chú |
|:---|:---|:---|:---|
| `brand_registry` | Danh mục | Vĩnh viễn | Nguồn sự thật cho liên kết & truy vấn thu thập |
| `raw_posts` | Quan hệ | — | 1 bản ghi/bài |
| `engagement_snapshots` | Hypertable (chunk 1 ngày) | 30 ngày | Dữ liệu tương tác thô |
| `posts_scored` | Hypertable (chunk 1 ngày) | 90 ngày | Nén theo `brand_id` sau 7 ngày; phục vụ huấn luyện lại |
| `brand_metrics` | Hypertable (chunk 7 ngày) | Vĩnh viễn | Chỉ số tổng hợp |
| `alerts` | Quan hệ | Vĩnh viễn | Vòng đời cảnh báo + phản hồi |

---

## 6. Mô hình đánh giá rủi ro

### 6.1. CRS — Điểm rủi ro cấp bài viết

$$CRS = \min\big(100,\; 100 \cdot (0.50\,C + 0.10\,S + 0.40\,P)\big)$$

| Thành phần | Công thức | Ý nghĩa |
|:---|:---|:---|
| **C** — Nội dung | 0.50·neg + 0.20·max(anger, disgust) + 0.30·severity | Bài nói gì và nghiêm trọng đến đâu |
| **S** — Nguồn | 0.70·author_reach + 0.30·verified | Ai nói (author_reach = log₁₀(followers+1)/6) |
| **P** — Lan truyền | 0.50·velocity + 0.25·acceleration + 0.25·engagement | Đang lan nhanh tới đâu |

**Luật cổng & sàn:**
- **Cổng nội dung:** neg < 0.30 ⇒ CRS ≤ 20. Bài tích cực/quảng cáo dù viral cũng không bị coi là khủng hoảng.
- **Sàn nguồn uy tín:** severity ≥ 0.9, neg ≥ 0.75 và (tích xanh hoặc reach ≥ 0.8) ⇒ CRS ≥ 70, cảnh báo ngay không cần chờ tương tác tăng.
- Thiếu `followers` ⇒ author_reach mặc định 0.2 (~150 người theo dõi).

### 6.2. BCI — Chỉ số khủng hoảng cấp thương hiệu
BCI được tính **riêng cho từng thương hiệu** trên mỗi cửa sổ (5m/15m/60m/24h):

$$BCI = 100 \cdot (0.30\,A_{vol} + 0.25\,A_{neg} + 0.30\,A_{crit} + 0.15\,A_{diff})$$

| Thành phần | Đo lường |
|:---|:---|
| A_vol | Đột biến khối lượng so với đường cơ sở cùng khung giờ 14 ngày (z-score/5) |
| A_neg | Tỷ lệ tiêu cực tăng vượt mức nền, **làm mượt Laplace (m = 3)** để một bài tiêu cực đơn lẻ không tạo báo động giả |
| A_crit | Số bài CRS ≥ 70 và có bài CRS ≥ 85 hay không |
| A_diff | Độ phân tán: số nền tảng và số tác giả độc lập |

### 6.3. Thang cấp độ & SLA
| Cấp | Điểm | Trạng thái | Phản hồi |
|:---:|:---:|:---|:---|
| 0 | 0–24 | Bình thường | Theo dõi tự động |
| 1 | 25–49 | Theo dõi | Trong ngày |
| 2 | 50–69 | Nguy cơ cao | 60 phút |
| 3 | 70–84 | Nghiêm trọng | 15 phút |
| 4 | 85–100 | Khẩn cấp | Ngay lập tức |

---

## 7. Vòng đời mô hình ngôn ngữ

```mermaid
flowchart LR
    A["Thu thập dữ liệu thô<br/>(Google News, BKAI corpus)"] --> B["Gán nhãn tự động<br/>bằng LLM (Gemini Flash Lite)"]
    B --> C["Phase A<br/>Huấn luyện đa ngôn ngữ"]
    C --> D["Phase B<br/>Tinh chỉnh miền khủng hoảng"]
    D --> E["Xuất ONNX + lượng tử int8<br/>+ hiệu chỉnh Isotonic"]
    E --> F["Triển khai vào Spark"]
    F --> G["Phản hồi chuyên viên<br/>(feedback_correct)"]
    G -.->|"Dữ liệu huấn luyện lại"| B
```

- **Gán nhãn bằng LLM:** gom 10 bài/request, cắt tiêu đề + sapo, bỏ trường giải thích để giảm ~75% token đầu vào và ~50% token đầu ra.
- **Hai pha huấn luyện:** pha A học biểu diễn đa ngôn ngữ chung; pha B tinh chỉnh trên dữ liệu khủng hoảng tiếng Việt với 3 đầu ra đồng thời (sentiment, emotion, crisis taxonomy).
- **Tối ưu suy luận:** lượng tử động int8 giảm ~75% dung lượng (≈1.1 GB → ≈280 MB), suy luận ~20–30 ms/mẫu trên CPU.
- **Vòng phản hồi:** cảnh báo bị đánh giá là báo động giả trở thành mẫu cho đợt huấn luyện lại.

---

## 8. Triển khai & vận hành

### 8.1. Mô hình triển khai
```mermaid
flowchart TB
    subgraph HOST["Máy chủ / Máy cá nhân"]
        I["Ingestion Service<br/>(chạy trên host)"]
        subgraph DC["Docker Compose"]
            K["kafka (KRaft)"]
            KI["kafka-init<br/>(tạo topic)"]
            KU["kafka-ui :8080"]
            P["postgres / TimescaleDB :5432"]
            S["spark<br/>local[*]"]
            ST["streamlit :8501"]
        end
    end
    I --> K
    KI --> K
    K --> S
    S --> P
    P --> ST
    KU --> K
```

### 8.2. Cấu hình tài nguyên mặc định
| Tham số | Giá trị | Lý do |
|:---|:---|:---|
| Số luồng Spark | `local[*]` | Tận dụng đa lõi CPU trên máy chạy Docker |
| Phân vùng Kafka | 1 | Đủ cho tải phát triển và kiểm thử cục bộ |
| Chu kỳ micro-batch | 15 giây | Cân bằng độ trễ và chi phí suy luận |
| Tối đa bản ghi/batch | 1.000 | Tránh batch quá lớn khi phát lại |
| Tăng tốc phần cứng | CPU | Ảnh Docker dùng ONNX Runtime & PyTorch bản CPU |

### 8.3. Quy trình vận hành cơ bản
1. Khởi động hạ tầng: `docker compose up --build -d` (tự tạo topic, schema, dữ liệu danh mục).
2. Cấu hình nguồn trong `configs/ingestion_sources.json` và token trong `.env`.
3. Chạy thu thập: `python -m src.ingestion.service` (hoặc `--once`, `--config <file>`).
4. Theo dõi: Kafka UI (`:8080`), log Spark, Streamlit (`:8501`).
5. Bật NER tầng 4 khi cần độ phủ cao hơn (lần đầu tải mô hình ~1.1 GB, được cache trong volume).

---

## 9. Độ tin cậy & khả năng chịu lỗi

| Tình huống | Cơ chế xử lý |
|:---|:---|
| Kafka gián đoạn | Producer ghi tạm vào **SQLite spool** bền vững, tự gửi lại khi kết nối phục hồi |
| Bản ghi sai định dạng / thiếu trường | Định tuyến sang `dead_letter`, không vào luồng chính |
| Spark dừng giữa batch | Checkpoint Structured Streaming + Upsert an toàn (`ON CONFLICT DO UPDATE`) tránh trùng bản ghi |
| Token Apify cạn hạn mức | Tự xoay token, tạm nghỉ token bị giới hạn tốc độ, cảnh báo khi cạn toàn bộ |
| Reddit chặn truy cập | Tự chuyển sang Arctic Shift |

---

## 10. Kết quả hiện trạng

### 10.1. Chạy thử đầu-cuối với bộ dữ liệu tổng hợp tiếng Việt `test2.jsonl` (PhoBERT + NER)
> **Quy ước dữ liệu:** Các tập dữ liệu thuộc nguồn **BKAI** chỉ dùng cho bước **huấn luyện mô hình**; bộ dữ liệu tiếng Việt **`test2.jsonl`** được sử dụng để chạy thử nghiệm luồng dữ liệu đầu-cuối.

| Chỉ số | Kết quả |
|:---|:---|
| Bản ghi thu thập & đẩy vào Kafka | **457 / 457**, 0 lỗi, 0 vào spool (5,50 giây) |
| Bài viết lưu vào `raw_posts` | **417** (40 snapshot trùng `post_id` được gộp) |
| Cặp (bài, thương hiệu) được chấm điểm | **449** (trong đó **68** dòng thuộc bài đa thương hiệu, `link_confidence` TB **0,984**) |
| Phân bố sắc thái (PhoBERT-base-v2) | Tiêu cực: **189 (42,1%)** · Tích cực: **181 (40,3%)** · Trung tính: **79 (17,6%)** |
| Bài rủi ro cao (`CRS ≥ 70`) / khẩn cấp (`CRS ≥ 85`) | **145** bài / **37** bài (CRS TB **43,43**, đỉnh **94,56**) |
| Bản ghi chỉ số `brand_metrics` | **979** cửa sổ (đỉnh BCI **100,0** — Cấp 4) |
| Cảnh báo phát sinh | **8** (6 Cấp 1 tự đóng sau ≥ 60p; **2** đang mở: `vinfast` Cấp 3 BCI 71,7 & `shopee` Cấp 2 BCI 61,6) |

**Nhận xét:** Hệ thống chạy ổn định trong cụm Docker với PhoBERT-base-v2 (`pyvi`), NER tiếng Việt (`NlpHUST/ner-vietnamese-electra-base`) và trọng số CRS `0.50/0.10/0.40`, phát hiện chính xác 2 thương hiệu có đợt bùng phát và tự động đóng 6 cảnh báo mức theo dõi khi BCI hạ dưới ngưỡng ≥ 60 phút.

### 10.2. Mức độ hoàn thiện theo phân hệ
| Phân hệ | Trạng thái |
|:---|:---|
| Thu thập đa nguồn, spool, lưu trữ | ✅ Hoàn thiện |
| Liên kết thực thể 2 tầng & khử nhập nhằng | ✅ Hoàn thiện (NER tắt mặc định trong Docker để khởi động nhanh) |
| Phân loại đa nhiệm ONNX (3 đầu ra) | ✅ Hoàn thiện |
| Lan truyền & ước lượng 1 snapshot | ✅ Hoàn thiện |
| CRS / BCI / Cảnh báo | ✅ Hoàn thiện |
| Dashboard Streamlit + Human-in-the-Loop | ✅ Hoàn thiện |
| Tự động phát hiện thương hiệu mới (NER + LLM) | 🟡 Đã phát triển & kiểm thử trên nhánh `feat/auto-brand-discovery-ner-llm`, chưa gộp |
| Tóm tắt nguyên nhân cảnh báo bằng LLM | ⚪ Mới ở mức thiết kế |
| Suy luận GPU | ⚪ Chưa hỗ trợ |

---

## 11. Quá trình phát triển & các quyết định thiết kế

| Giai đoạn | Nội dung chính |
|:---|:---|
| **1. Nền tảng** | Kafka + Spark + PostgreSQL, hợp đồng `raw_mentions`, liên kết thực thể đa tầng |
| **2. Mô hình** | Gán nhãn bằng LLM, huấn luyện 2 pha, xuất ONNX int8, hiệu chỉnh xác suất |
| **3. Chấm điểm** | CRS, BCI, cảnh báo 5 cấp; dedup MinHash/LSH; engagement snapshot |
| **4. Tinh gọn mô hình điểm** | Bỏ hệ số ngữ cảnh ngành và hệ số phạt trùng lặp; xử lý trường hợp 1 snapshot; làm mượt Laplace cho BCI |
| **5. Vận hành hóa** | Cấu hình nguồn bằng JSON, xoay token, thu thập tuần tự liên tục, lưu trữ JSONL, CI |
| **6. Trực quan** | Chuyển Grafana → Streamlit, thêm Human-in-the-Loop |
| **7. Làm sạch phạm vi** | Bỏ `brand_query` khỏi liên kết; bỏ YouTube/TikTok |
| **8. Dữ liệu thử nghiệm** | Dữ liệu tổng hợp đa nền tảng bằng LLM (`test2.jsonl`) và dữ liệu replay sự cố thật (`test1.jsonl`) |
| **9. Danh mục tự mở rộng** | NER + LLM phát hiện & đăng ký thương hiệu mới (nhánh feature) |
| **10. Đồng bộ & Kiểm định** | CRS/BCI thích ứng theo tín hiệu, Việt hóa & bộ lọc `crisis_type` trên Streamlit, sửa `alerts.top_crisis_type`, script huấn luyện local (`train_phobert_local.py`) và kiểm chứng IAA Cohen's/Fleiss' Kappa (`compute_iaa_kappa.py`) |

**Một số quyết định đáng chú ý:**
- *Bỏ hệ số phạt trùng lặp khỏi CRS:* hệ số phạt có thể làm chìm khủng hoảng thật khi nhiều người chia sẻ cùng nội dung; thay vào đó lưu cờ để lọc.
- *Bỏ hệ số ngữ cảnh ngành:* khó hiệu chỉnh khách quan, làm giảm tính giải thích được.
- *Ước lượng v₀ khi chỉ có 1 snapshot:* phần lớn bài chỉ được cào một lần; nếu không ước lượng, thành phần lan truyền gần như luôn bằng 0.
- *Truy vấn thu thập theo `canonical_name`:* đơn giản, bao phủ đúng danh mục, không gán cứng thương hiệu vào cấu hình.

---

## 12. Hạn chế & rủi ro

| Hạn chế | Ảnh hưởng | Hướng giảm thiểu |
|:---|:---|:---|
| Suy luận chỉ chạy CPU | Thông lượng giới hạn khi có đợt bùng phát lớn | Hỗ trợ GPU (ONNX CUDA, mô hình FP16) |
| Phụ thuộc Apify (chi phí, hạn mức) | Gián đoạn nguồn Facebook | Bổ sung nguồn thay thế, lịch thu thập thích ứng |
| Danh mục thương hiệu cập nhật thủ công | Bỏ sót thương hiệu mới nổi | Gộp tính năng phát hiện thương hiệu NER + LLM |
| Chất lượng mô hình với câu ngắn/mỉa mai | Sai sắc thái một số ca biên | Huấn luyện lại bằng phản hồi chuyên viên |
| Trọng số CRS/BCI đặt theo chuyên gia | Chưa tối ưu theo dữ liệu thật | Hiệu chỉnh trọng số bằng dữ liệu cảnh báo có nhãn |
| NER tầng 4 tắt mặc định trong Docker | Giảm độ phủ tên tổ chức lạ | Bật khi đủ tài nguyên, cache mô hình trong image |

---

## 13. Hướng phát triển

### Ngắn hạn
1. Gộp nhánh **tự động phát hiện thương hiệu (NER + LLM)** (`feat/auto-brand-discovery-ner-llm`) vào `master`.
2. Hiệu chỉnh lại ca kiểm thử mô hình và bổ sung bộ đánh giá chất lượng (precision/recall theo nhãn).
3. Đánh giá đầu-cuối bằng bộ 800 bài LLM để đo tỷ lệ cảnh báo đúng.

### Trung hạn
4. **Tóm tắt nguyên nhân cảnh báo bằng LLM** (chạy nền mỗi 15 phút, ngoài luồng thời gian thực).
5. Hỗ trợ GPU cho suy luận; tách dịch vụ suy luận riêng để mở rộng độc lập với Spark.
6. Hiệu chỉnh trọng số CRS/BCI dựa trên dữ liệu phản hồi `feedback_correct`.

### Dài hạn
7. Mở rộng nền tảng và ngôn ngữ; giám sát đối thủ cạnh tranh song song.
8. Triển khai phân tán (Kafka nhiều broker, Spark cluster) và giám sát vận hành (metrics, tracing).
9. Tự động hóa vòng huấn luyện lại định kỳ (MLOps) với kiểm định trước khi đưa mô hình mới vào luồng.

---

## Phụ lục — Tài liệu liên quan
- [README.md](../README.md) — hướng dẫn chạy nhanh
- [system_architecture.md](system_architecture.md) — kiến trúc tổng thể chi tiết
- [data_architecture.md](data_architecture.md) — đặc tả dữ liệu & công thức
- [system_components.md](system_components.md) — chi tiết từng thành phần
- [entity_recognition_and_linking.md](entity_recognition_and_linking.md) — module liên kết thực thể
