# Báo cáo Phân tích Tập Dữ liệu Huấn luyện BKAI v2 (12 Nhóm Crisis Mới)

- **File dữ liệu:** [bkai_labeled_final.jsonl](file:///D:/MonHoc/Big%20Data/Realtime%20Reputation%20&%20Crisis%20Monitoring/data/training/bkai_labeled_final.jsonl)
- **Nguồn gốc:** 5.147 bài báo tiếng Việt duy nhất (`0` trùng lặp) lọc ứng viên khủng hoảng từ **BKAI News Corpus**.
- **Quy trình gán nhãn:** Bán tự động bằng LLM (`gemini-3.5-flash-lite` / `gemini-3.1-flash-lite`), Mini-batch Prompting (10 bài/request), Smart Slicing (tối đa 1.200 ký tự), kèm quy tắc phân ranh giới 12 nhóm Crisis (thay `other` bằng **`financial_risk`**).
- **Lược đồ đầu ra sạch:** Chỉ giữ đúng 3 đầu nhãn huấn luyện (`sentiment`, `emotion`, `crisis_type`) cùng `post_id`, `text`, `platform`, `created_at`, `scraped_at`; đã loại bỏ hoàn toàn các trường metadata trung gian (`matched_keywords`, `matched_brands`, `matched_crisis_hints`, `brand_query`, `url`, `author_id`, `author_name`, `followers`, `verified`, `likes`, `comments`, `shares`, `labeled_by`) và các trường không dùng (`spam`, `severity`).
- **Kiểm duyệt đồng thuận (IAA — Cohen's Kappa):** Hai thành viên gán độc lập 200 mẫu mù ([blind_samples.csv](file:///D:/MonHoc/Big%20Data/Realtime%20Reputation%20&%20Crisis%20Monitoring/data/annotations/blind_samples.csv)) theo [guideline_v1.md](file:///D:/MonHoc/Big%20Data/Realtime%20Reputation%20&%20Crisis%20Monitoring/data/annotations/guideline_v1.md), phân xử 103 ca bất đồng trong [adjudication_v1.csv](file:///D:/MonHoc/Big%20Data/Realtime%20Reputation%20&%20Crisis%20Monitoring/data/annotations/adjudication_v1.csv) và lưu kết quả tại [iaa_report_v1.md](file:///D:/MonHoc/Big%20Data/Realtime%20Reputation%20&%20Crisis%20Monitoring/data/annotations/iaa_report_v1.md) (`ALL_SENTIMENT = 0.6969`, 6 nhãn đạt mức cao `>= 0.80`, 14 nhãn/nhóm đạt `0.60–0.79`, 3 nhãn `< 0.60`).

---

## 1. Thống kê tổng quan & Độ dài văn bản

| Chỉ số | Giá trị thực tế |
| :--- | :--- |
| Tổng số bài viết duy nhất | **5.147 bài** (`0` trùng lặp) |
| Bài có ≥ 1 nhãn Crisis | **2.968 bài** (**57,66%**) |
| Bài không có nhãn Crisis (`[]`) | **2.179 bài** (**42,34%**) |
| Số nhãn Crisis trên mỗi bài | 0 nhãn: 2.179 (42,3%) · 1 nhãn: 1.678 (32,6%) · 2 nhãn: 1.164 (22,6%) · 3+ nhãn: 126 (2,4%) |
| Độ dài ký tự (Smart Slicing) | Trung bình `1.158` · Trung vị `1.199` · p95 `1.200` |
| Độ dài từ | Trung bình `254` từ · Trung vị `262` từ · p95 `275` từ *(khớp `max_len = 256` của PhoBERT)* |
| Chia tập huấn luyện / kiểm định | Stratified 85% / 15% theo nhãn Crisis hiếm nhất (**4.375 Train** / **772 Validation**) |

---

## 2. Phân bố chi tiết 3 đầu nhãn

![Phân bố nhãn tập huấn luyện BKAI v2](../notebooks/data-prep/label_distribution.png)

### 2.1. Đầu 1 — Sentiment (3 lớp đơn nhãn)
| Nhãn | Số bài | Tỷ lệ |
| :--- | --: | --: |
| `negative` | 2.628 | 51,06% |
| `neutral` | 1.947 | 37,83% |
| `positive` | 572 | 11,11% |

### 2.2. Đầu 2 — Emotion (7 lớp đa nhãn)
| Nhãn | Số lượt | Tỷ lệ trên 5.147 bài |
| :--- | --: | --: |
| `anger` | 1.966 | 38,20% |
| `neutral` | 1.944 | 37,77% |
| `sadness` | 1.052 | 20,44% |
| `disgust` | 968 | 18,81% |
| `fear` | 873 | 16,96% |
| `joy` | 661 | 12,84% |
| `surprise` | 149 | 2,89% |

### 2.3. Đầu 3 — Crisis Taxonomy (12 nhóm đa nhãn mới)
| STT | Nhóm khủng hoảng (`crisis_type`) | Trọng số CRS | Số mẫu | Tỷ lệ trên 5.147 bài |
| :-: | :--- | :-: | --: | --: |
| 1 | `legal` | `0.9` | **1.413** | 27,45% |
| 2 | `fraud` | `1.0` | **1.026** | 19,93% |
| 3 | `operational` | `0.6` | **436** | 8,47% |
| 4 | **`financial_risk`** *(thay `other`)* | **`0.8`** | **348** | **6,76%** |
| 5 | `ethics_env` | `0.7` | **286** | 5,56% |
| 6 | `product_safety` | `1.0` | **279** | 5,42% |
| 7 | `data_breach` | `1.0` | **116** | 2,25% |
| 8 | `executive_scandal` | `0.9` | **114** | 2,21% |
| 9 | `product_quality` | `0.5` | **113** | 2,20% |
| 10 | `pricing` | `0.3` | **113** | 2,20% |
| 11 | `discrimination` | `0.8` | **79** | 1,53% |
| 12 | `customer_service` | `0.4` | **63** | 1,22% |

---

## 3. Đặc trưng cấu trúc & Đồng xuất hiện đa nhãn

![Đặc trưng cấu trúc tập huấn luyện BKAI v2](../notebooks/data-prep/dataset_overview_v2.png)

* **Top cặp nhãn đồng xuất hiện nhiều nhất:** `fraud + legal` (624), `legal + operational` (107), `ethics_env + legal` (95), `financial_risk + legal` (81), `executive_scandal + legal` (70).
* **Tách biệt tốt giữa `financial_risk` và `fraud`:** Chỉ đồng xuất hiện ở **37 / 348 bài** (`10,6%`), chứng tỏ 2 nhóm được phân tách ranh giới rõ ràng.
* **Cân bằng tốt cho huấn luyện:** **10 / 12 nhóm** đạt `> 110` mẫu; 2 nhóm hiếm nhất (`discrimination`: 79, `customer_service`: 63) được hỗ trợ bằng phân tầng theo nhãn hiếm nhất và `crisis_pos_weight = sqrt((N - pos) / pos)` kẹp `[1.0, 8.0]` trong [phase_b_phobert_domain_finetune.ipynb](file:///D:/MonHoc/Big%20Data/Realtime%20Reputation%20&%20Crisis%20Monitoring/training/phase_b_phobert_domain_finetune.ipynb).
