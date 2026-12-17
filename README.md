# Real-Time Reputation & Crisis Monitoring

Dự án xây dựng nền tảng giám sát danh tiếng và phát hiện khủng hoảng truyền thông theo thời gian thực, bao gồm luồng thu thập dữ liệu (ingestion), liên kết thực thể đa ngữ (entity linking), phân tích NLP đa nhiệm và cảnh báo. Các notebook huấn luyện mô hình và gắn nhãn tự động trong `notebooks/` chỉ phục vụ chuẩn bị dữ liệu huấn luyện, không phải job streaming vận hành.

## Mục tiêu
- Thu thập các bài viết công khai liên quan đến thương hiệu và thực thể mục tiêu
- Làm sạch, chuẩn hóa và phân tích văn bản tiếng Việt / đa ngữ
- Nhận diện thương hiệu được nhắc tới và trích xuất các tín hiệu sắc thái (sentiment), cảm xúc (emotion), nhóm khủng hoảng (crisis taxonomy) và spam
- Tính điểm rủi ro khủng hoảng cấp bài viết (**CRS**) và chỉ số khủng hoảng tổng hợp cấp thương hiệu (**BCI**)
- Phát hiện bất thường theo cửa sổ trượt thời gian và kích hoạt cảnh báo

## Kiến trúc hệ thống
Apify / Reddit / JSONL → Kafka (`raw_mentions` / `dead_letter`) → Spark Structured Streaming (Entity Linking + MinHash/LSH Dedup + Phase-B XLM-RoBERTa ONNX + Snapshot Propagation/CRS + BCI Windows + Alerts) → PostgreSQL/TimescaleDB & Kafka (`alerts`) / Webhook → Streamlit Dashboard

## Cấu trúc dự án
- `docs/`: tài liệu kiến trúc, ghi chú nghiên cứu và hướng dẫn vận hành
- `src/`: mã nguồn các module nghiệp vụ (`ingestion`, `processing`, `enrichment`, `models`, `scoring`, `streaming`, `storage`, `alerts`, `dashboard`, `config`)
- `configs/`: cấu hình cho Kafka, Spark, PostgreSQL và nguồn thu thập (`ingestion_sources.json`)
- `data/`: dữ liệu thô, dữ liệu đã xử lý và các file mẫu
- `notebooks/`: phân tích khám phá, thu thập dữ liệu mẫu và huấn luyện mô hình
- `scripts/`: script khởi tạo CSDL, demo và triển khai
- `tests/`: unit test và integration test

## Hướng dẫn chạy nhanh
1. Khởi tạo môi trường Python và cài đặt thư viện (`pip install -r requirements.txt`)
2. Tạo file `.env` từ `.env.example`
3. Chạy `docker compose up --build -d` để khởi động Kafka, PostgreSQL/TimescaleDB, Streamlit Dashboard và luồng xử lý Spark
4. Cấu hình các nguồn thu thập trong `configs/ingestion_sources.json` (hoặc trỏ `INGESTION_SOURCES_FILE` tới file JSON khác; xem mẫu tại `configs/ingestion_sources.example.json`) và điền `APIFY_API_TOKEN` / `APIFY_API_TOKENS` trong `.env` nếu sử dụng nguồn Apify
5. Chạy `python -m src.ingestion.service` để thu thập dữ liệu từ các adapter đã cấu hình và đẩy lên Kafka; theo dõi log Spark bằng `docker compose logs -f spark`
6. Mở Streamlit Dashboard tại http://localhost:8501 (hoặc chạy cục bộ bằng `streamlit run src/dashboard/app.py`) — giao diện kết nối trực tiếp tới PostgreSQL/TimescaleDB để hiển thị KPI, BCI, CRS, danh sách bài rủi ro cao và quản lý cảnh báo

Để chạy pipeline phân tích độc lập không cần Kafka/Spark/PostgreSQL (entity linking + bộ phân loại ONNX + tính CRS):

```powershell
python -m src.processing.post_analysis `
  --input data/samples/news_ingestion_test.jsonl `
  --output data/processed/analyzed.jsonl `
  --limit 20
```

Thêm `--no-linking --brand-id vinfast` để bỏ qua bước NER và chấm điểm mọi bài viết theo một thương hiệu cố định. Dùng `--no-calibration` nếu muốn tắt bộ hiệu chỉnh xác suất Isotonic.

## Kafka consumer & lần chạy đầu tiên

Lệnh `docker compose up` sẽ chạy trước service one-shot `kafka-init` để tạo sẵn các topic `raw_mentions`, `dead_letter` và `alerts` trước khi Spark khởi động. Nếu thiếu bước này, Spark sẽ báo lỗi `UnknownTopicOrPartitionException` và khởi động lại liên tục.

Kafka UI (http://localhost:8080) chỉ hiển thị consumer group sau khi Spark hoàn tất micro-batch đầu tiên. Ở lần chạy lạnh đầu tiên, micro-batch này cần chờ tải mô hình NER tầng 4 (`Davlan/xlm-roberta-base-ner-hrl`, khoảng ~1.1 GB), nên tab **Consumers** có thể trống trong vài phút. Mô hình được lưu cache trong Docker volume `hf_cache` nên chỉ cần tải một lần duy nhất.

```powershell
# Kiểm tra consumer group, partition và độ trễ lag (tên lấy từ KAFKA_CONSUMER_GROUP)
docker compose exec kafka kafka-consumer-groups --bootstrap-server localhost:29092 `
  --describe --group reputation-spark-consumer

# Theo dõi micro-batch đầu tiên của Spark
docker compose logs -f spark
```

Đặt `NER_ENABLED=false` để bỏ qua việc tải mô hình NER và dùng regex fallback khi muốn kiểm thử nhanh:

```powershell
$env:NER_ENABLED="false"; docker compose up -d spark
```

`SPARK_KAFKA_STARTING_OFFSETS` mặc định là `latest`, nên các message được đẩy lên trước khi Spark khởi động sẽ không được đọc lại. Đổi sang `earliest` (và xóa volume `spark_checkpoints` một lần) nếu muốn chạy lại dữ liệu thử nghiệm cũ.

Toàn bộ biến môi trường và việc nạp file `.env` được tập trung tại `src/config/settings.py`; các module trong ứng dụng sử dụng đối tượng `settings` dùng chung thay vì đọc trực tiếp từ môi trường tiến trình.

Các cấu hình phân tích và cảnh báo chính: `TEXT_ANALYSIS_ENABLED`, `PHASE_B_MODEL_DIR`, `CRISIS_THRESHOLD_DEFAULT`, `CRISIS_THRESHOLD_SENSITIVE`, `DUPLICATE_DETECTION_ENABLED`, `DUPLICATE_SIMILARITY_THRESHOLD`, `DUPLICATE_LOOKBACK_HOURS`, `ALERT_MIN_LEVEL`, `ALERT_COOLDOWN_MINUTES`, `ALERT_WEBHOOK_URL`, `APIFY_API_TOKENS`, `INGESTION_SOURCES_FILE`, `INGESTION_ARCHIVE_DIR`, `INGESTION_ARCHIVE_MODE`, `BRAND_DISCOVERY_ENABLED`, `BRAND_AUTO_REGISTER_ENABLED`, `BRAND_REGISTRY_REFRESH_SECONDS`, `ENRICHMENT_LLM_PROVIDER`, `ENRICHMENT_LLM_API_KEY`, `ENRICHMENT_LLM_MODEL` (mặc định `gemini-3.5-flash-lite`).

## Tự động phát hiện & thêm thương hiệu (NER + LLM)

Hệ thống hỗ trợ tự động phát hiện các tổ chức/thương hiệu mới chưa có trong `brand_registry`:
1. Tầng 4 NER (`Davlan/xlm-roberta-base-ner-hrl`) trong Spark trích xuất các thực thể `ORG` chưa khớp (`UNKNOWN_ORG`) và tích luỹ vào bảng `brand_candidates`.
2. Worker làm giàu bất đồng bộ (`src/enrichment/service.py`) gọi LLM (mặc định **Gemini `gemini-3.5-flash-lite`**, hỗ trợ cả OpenAI-compatible) để kiểm chứng có phải thương hiệu thật hay không và sinh metadata chuẩn (`brand_id`, `canonical_name`, `aliases`, `products`, `domains`, `ambiguous_aliases`).
3. Các thương hiệu đạt độ tin cậy cao (`BRAND_AUTO_REGISTER_ENABLED=true`, `confidence >= BRAND_AUTO_REGISTER_MIN_CONFIDENCE`) được tự động đăng ký vào `brand_registry`; các trường hợp cần duyệt có thể xem và phê duyệt trực tiếp trên Streamlit Dashboard hoặc qua CLI.
4. Spark worker tự động hot-reload `brand_registry` theo chu kỳ `BRAND_REGISTRY_REFRESH_SECONDS` (mặc định 300s) mà không cần tải lại mô hình NER.

```powershell
# Chạy 1 lượt làm giàu ứng viên từ PostgreSQL
python -m src.enrichment.service --once

# Hoặc chạy liên tục theo chu kỳ (mặc định 300s)
python -m src.enrichment.service --daemon --interval 300

# Thử nghiệm phát hiện & làm giàu trực tiếp từ một đoạn văn bản (không ghi DB)
python -m src.enrichment.service --from-text "Khách hàng phàn nàn về chất lượng giao hàng của Giao Hàng Nhanh" --dry-run

# Xem danh sách / duyệt / từ chối ứng viên qua CLI
python -m src.enrichment.service --list-pending
python -m src.enrichment.service --approve "giao hàng nhanh"
```

## Dashboard Streamlit

Giao diện giám sát thời gian thực được xây dựng hoàn toàn bằng Python với **Streamlit + Plotly** tại `src/dashboard/app.py` (tầng truy vấn SQL tách riêng tại `src/dashboard/queries.py`), chạy trong container `streamlit` (cổng `8501`) hoặc trực tiếp trên máy local:

```powershell
streamlit run src/dashboard/app.py --server.port 8501
```

Các tính năng chính trên Dashboard:
- Bộ lọc theo **Thương hiệu**, **Khoảng thời gian**, **Cửa sổ BCI** (`5m`/`15m`/`60m`/`24h`), ngưỡng CRS và chế độ tự động làm mới.
- Thẻ KPI tổng quan: tổng bài đã chấm điểm, bài rủi ro cao (`CRS ≥ 70`), CRS trung bình, tỷ lệ tiêu cực, BCI hiện tại, số cảnh báo mở và độ trễ pipeline p95.
- Biểu đồ diễn biến BCI theo thương hiệu, khối lượng & tỷ lệ tiêu cực, CRS theo thương hiệu, phân bố nhóm khủng hoảng và phân bố sắc thái.
- Bảng bài viết rủi ro cao kèm link bấm trực tiếp, cùng biểu mẫu **Human-in-the-Loop** cho phép chuyên viên cập nhật trạng thái (`acknowledged` / `investigating` / `resolved` / `false_alarm`) và phản hồi độ chính xác trực tiếp vào bảng `alerts`.
- Khu vực **Thương hiệu mới phát hiện (NER + LLM)** hiển thị bảng `brand_candidates`, ngữ cảnh mẫu, JSON đề xuất từ LLM và nút duyệt/từ chối để đăng ký trực tiếp vào `brand_registry`.

## Ghi chú vận hành
- **Ingestion service** hỗ trợ chạy định kỳ Apify Actor (có xoay vòng nhiều token qua `APIFY_API_TOKENS`), thu thập Reddit công khai qua `.json` có fallback tự động sang Arctic Shift (`type: "reddit"`), tự sinh truy vấn động từ bảng PostgreSQL `brand_registry` (`use_brand_registry: true`) và đọc file JSONL từ crawler bên ngoài. Bản ghi lỗi được đẩy sang Kafka topic `dead_letter`, còn khi Kafka broker gián đoạn, message sẽ được lưu tạm an toàn vào SQLite spool cục bộ và tự gửi lại khi kết nối phục hồi.
- **Spark streaming job** đọc từ `raw_mentions`, khử trùng lặp theo `post_id` trong mỗi micro-batch, chạy liên kết thực thể 4 tầng, phát hiện trùng lặp nội dung MinHash/LSH (`is_duplicate`, `cluster_id`), tính tốc độ/gia tốc tương tác từ `engagement_snapshots` (kèm ước lượng vận tốc ban đầu $v_0$ và tái phân bổ trọng số khi mới có 1 snapshot), và phân loại đa nhiệm bằng mô hình Phase-B ONNX (`models/phase_b_domain/crisis_model_int8.onnx`: sentiment, emotion, 12 nhóm crisis taxonomy, spam). Sau đó job tính điểm CRS cho từng bài, ghi vào `raw_posts`, `post_entities`, `engagement_snapshots`, `posts_scored`, tổng hợp chỉ số BCI theo các cửa sổ trượt (`5m`, `15m`, `60m`, `24h`) vào `brand_metrics`, và đánh giá cảnh báo chống nhiễu (anti-flapping) vào bảng `alerts`, webhook (`ALERT_WEBHOOK_URL`) và Kafka topic `alerts`.
