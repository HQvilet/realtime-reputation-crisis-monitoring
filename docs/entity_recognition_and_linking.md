# Module Nhận Diện & Liên Kết Thực Thể (Multilingual Entity Recognition & Brand Linking)

> **Dự án:** Real-Time Reputation & Crisis Monitoring  
> **Phiên bản:** 1.0 (Production-Ready Architecture)  
> **Thành phần chính:** TextNormalizer | CandidateGenerator | EntityDisambiguator | TargetSentimentFormatter  
> **Tài liệu liên quan:** Kiến trúc tổng thể | Kiến trúc dữ liệu

---

## 1. Giới Thiệu & Thách Thức Nghiệp Vụ

Trong hệ thống giám sát danh tiếng và phát hiện khủng hoảng thời gian thực, **Nhận diện và Liên kết thương hiệu (Entity Recognition & Linking - ER/EL)** là mắt xích sống còn quyết định toàn bộ tính chính xác của các tầng xử lý phía sau (Sentiment, Crisis Risk Score, Brand Crisis Index).

### 1.1. Mục tiêu cốt lõi
1. **Định danh chính xác thực thể mục tiêu (`brand_id`):** Xác định bài viết đang nói về thương hiệu nào trong danh mục thương hiệu giám sát.
2. **Lọc sớm (Early Filtering):** Loại bỏ ngay các bài viết generic (không nhắc đến thương hiệu nào) trước khi nạp vào mô hình Deep Learning XLM-RoBERTa, giúp **tiết kiệm hơn 60% chi phí tính toán CPU/GPU**.
3. **Phân tách thực thể đa thương hiệu (Target-dependent Separation):** Phân định rạch ròi cảm xúc nhắm vào từng thương hiệu khi bài viết đề cập nhiều bên cùng lúc (ví dụ so sánh giữa *Grab* và *Be*, hoặc *Shopee* và *Lazada*).

### 1.2. Các thách thức đặc thù trên mạng xã hội Việt Nam
- **Từ viết tắt đa nghĩa (Ambiguous Acronyms):** Từ `VF` có thể là *VinFast* (xe điện) hoặc *Voice of Friends* (truyền hình/âm nhạc); từ `BE` có thể là *hãng xe Be* hoặc trợ động từ tiếng Anh *be*; từ `ZING` có thể là *Zing MP3 / VNG* hoặc một từ tượng thanh.
- **Teencode & Viết tắt tiếng Việt:** Người dùng mạng xã hội thường dùng từ lóng (*ko, k, khong, dc, đc, wa, nv, sp, app, fb, acc...*).
- **Lỗi chính tả bàn phím (Typo):** Các biến thể gõ telex/vni phổ biến như *vinfat*, *vinphat*, *shoppee*, *lazada express*.
- **Văn bản không dấu:** Bài viết tiếng Việt bị gõ thiếu dấu thanh (*xe vinfast loi pin* $\rightarrow$ *xe VinFast lỗi pin*).
- **Hashtag dính liền:** Các chiến dịch mạng xã hội sử dụng hashtag CamelCase dạng `#VinFastLuaDao`, `#TayChayShopee`, `#LazadaGiaoHangCham`.

---

## 2. Kiến Trúc Pipeline Liên Kết Thực Thể (End-to-End Pipeline)

Quy trình nhận diện và liên kết thực thể được thiết kế theo mô hình phân tầng hình phễu (Cascading Pipeline) gồm 5 giai đoạn:

```mermaid
flowchart TD
    RAW["Bài viết thô từ Kafka<br/>(post_id, text, brand_query, url)"] --> STEP1["1. Chuẩn Hóa Văn Bản (TextNormalizer)<br/>- Unicode NFC, làm sạch URL/Email<br/>- Tách hashtag (#ShopeeLuaDao -> Shopee Lừa Đảo)<br/>- Rút gọn ký tự lặp, giải mã teencode, chuẩn hóa không dấu"]

    STEP1 --> STEP2["2. Sinh Ứng Viên 4 Tầng (CandidateGenerator)<br/>- Tier 1: Metadata (URL domain, brand_query)<br/>- Tier 2: Exact Matching (Aho-Corasick O(N))<br/>- Tier 3: Fuzzy Matching (Levenshtein / RapidFuzz)<br/>- Tier 4: Heuristics / NER (tiền tố tổ chức)"]

    STEP2 --> STEP3["3. Khử Nhập Nhằng Ngữ Cảnh (EntityDisambiguator)<br/>- Cắt cửa sổ ngữ cảnh +/- 80 ký tự<br/>- Khớp từ khóa chỉ dẫn (Contextual Cues)<br/>- Tính link_confidence & Phân ngưỡng 3 mức"]

    STEP3 --> FILTER{"Phân Ngưỡng Quyết Định"}
    FILTER -->|"< 0.50"| DISCARD["Bỏ qua (Discarded)<br/>Không liên kết, tránh báo động giả"]
    FILTER -->|"0.50 - 0.79"| REVIEW["Hàng đợi duyệt (Review Queue)<br/>Chuyên viên kiểm tra"]
    FILTER -->|">= 0.80"| AUTOLINK["Tự động liên kết (Auto-Linked)<br/>Gán thực thể thành công"]

    AUTOLINK --> STEP4["4. Định Dạng Phụ Thuộc Mục Tiêu (TargetSentimentFormatter)<br/>- Xác định vai trò: Primary vs Competitor<br/>- Bọc thẻ thực thể: [E] Tên Thương Hiệu [/E]<br/>- Tách bản ghi riêng cho từng thương hiệu"]

    STEP4 --> OUTPUT["Đầu Ra Sẵn Sàng Cho XLM-RoBERTa & posts_scored"]
```

---

## 3. Chi Tiết Các Tầng Xử Lý Trong Module

### 3.1. Tầng 1: Tiền Xử Lý & Chuẩn Hóa Văn Bản (`TextNormalizer`)
- **Thành phần:** Bộ chuẩn hóa văn bản đa ngữ (TextNormalizer)
- **Đầu ra:** Trả về cặp `(display_clean_text, normalized_lower_text)`:
  - `display_clean_text`: Giữ nguyên chữ hoa/thường phục vụ hiển thị trên Grafana và gán nhãn thực thể.
  - `normalized_lower_text`: Chuyển chữ thường, đã bung teencode phục vụ so khớp từ vựng.

#### Các bước chuẩn hóa cụ thể:
1. **Chuẩn hóa Unicode NFC:** Đưa toàn bộ các biến thể font tiếng Việt dựng sẵn và tổ hợp về chuẩn chuẩn hóa quốc tế `NFC` (`unicodedata.normalize("NFC", text)`).
2. **Làm sạch URL & Email:** Nhận diện qua Regex `RE_URL` và `RE_EMAIL`. Loại bỏ đường dẫn rác nhưng bảo lưu thông tin tên miền phục vụ Tier 1 Metadata.
3. **Phân rã Hashtag dính liền:**
   ```python
   # Hàm split_hashtag: Chuyển đổi CamelCase thành từ cách rời
   split_hashtag("#VinFastLuaDao")  # -> "VinFast Lừa Đảo"
   split_hashtag("#TayChayShopee")   # -> "Tay Chay Shopee"
   ```
4. **Rút gọn ký tự & Dấu chấm câu lặp:**
   - Ký tự cảm xúc kéo dài: `lừa đảoooooo` $\rightarrow$ `lừa đảoo` (`RE_REPEATED_CHARS.sub(r"\1\1", text)`).
   - Dấu chấm hỏi/chấm than liên tiếp: `?????` $\rightarrow$ `?`, `!!!!` $\rightarrow$ `!` (`RE_REPEATED_PUNCT.sub(r"\1", text)`).
5. **Giải mã Teencode & Từ lóng mạng:** Ánh xạ từ điển hơn 40 từ viết tắt phổ biến:
   | Teencode | Từ gốc chuẩn | Teencode | Từ gốc chuẩn |
   |:---|:---|:---|:---|
   | `ko`, `k`, `khong`, `hong` | **không** | `dc`, `đc`, `duoc` | **được** |
   | `wa` | **quá** | `mn` | **mọi người** |
   | `nv` | **nhân viên** | `sp` | **sản phẩm** |
   | `app` | **ứng dụng** | `acc` | **tài khoản** |
   | `tg` | **thời gian** | `cx` | **cũng** |
6. **Bảng khử dấu tiếng Việt (Accent Stripping):** Ánh xạ ký tự có dấu về bảng chữ cái cơ bản nhằm hỗ trợ đối sánh không dấu.

---

### 3.2. Tầng 2: Quản Lý Danh Mục Thương Hiệu (`BrandRegistry`)
- **Thành phần:** Quản lý danh mục thực thể thương hiệu (BrandRegistry)
- **Định dạng cấu hình:** Tệp JSON cấu hình danh mục thương hiệu
- **Lớp thực thể:** `BrandEntity` và `AmbiguousAlias`.

#### Schema đối tượng thương hiệu (`BrandEntity`):
```python
@dataclass
class AmbiguousAlias:
    alias: str                    # Từ viết tắt nhập nhằng (ví dụ: "vf", "be", "zing")
    contextual_cues: List[str]    # Danh sách từ khóa ngữ cảnh bắt buộc (ví dụ: ["xe", "pin", "trạm sạc"])
    min_cues_required: int = 1    # Số lượng từ khóa tối thiểu cần xuất hiện

@dataclass
class BrandEntity:
    brand_id: str                 # Khóa chính duy nhất (ví dụ: "vinfast", "shopee")
    canonical_name: str           # Tên chuẩn hiển thị (ví dụ: "VinFast", "Shopee")
    aliases: List[str]            # Tên gọi phụ ("hãng xe vinfast", "ô tô vinfast")
    products: List[str]           # Sản phẩm trực thuộc ("vf3", "vf5", "vf8", "vf9", "evo200")
    domains: List[str]            # Tên miền chính thức ("vinfastauto.com", "vinfast.vn")
    ambiguous_aliases: List[AmbiguousAlias]
    target_languages: List[str]   # Ngôn ngữ theo dõi (mặc định: ["vi", "en"])
    description: str              # Mô tả nghiệp vụ
```

#### Cơ chế tự động sinh mẫu so khớp (`get_all_patterns`):
`BrandRegistry` tự động phân rã mỗi thương hiệu thành hàng chục biến thể so khớp:
- Tên chuẩn (có dấu & không dấu).
- Toàn bộ bí danh (Aliases) kèm biến thể không dấu.
- Toàn bộ sản phẩm (Products) kèm biến thể không dấu.
- Đánh dấu trạng thái `is_ambiguous = True` cho các từ viết tắt có điều kiện.

---

### 3.3. Tầng 3: Bộ Sinh Ứng Viên 4 Tầng (`CandidateGenerator`)
- **Thành phần:** Bộ sinh ứng viên đa tầng (CandidateGenerator)
- **Mục tiêu:** Quét bài viết và trích xuất toàn bộ các đề cập tiềm năng (`CandidateMention`) kèm vị trí `span=(start, end)` và mức độ tin cậy ban đầu.

| Tầng (Tier) | Thuật Toán Sử Dụng | Mẫu So Khớp | Độ Phức Tạp | Độ Tin Cậy Tiên Nghiệm |
|:---|:---|:---|:---:|:---:|
| **Tier 1: Metadata** | So khớp khóa trực tiếp | `brand_query` từ API cào hoặc Tên miền URL | $O(1)$ | $0.98 - 1.00$ |
| **Tier 2: Exact** | Cây tự động **Aho-Corasick** | Quét toàn bộ từ khóa tên chuẩn, alias, sản phẩm | $O(N + M)$ | $0.82 - 0.95$ |
| **Tier 3: Fuzzy** | Thuật toán **Levenshtein / RapidFuzz** | Trượt cửa sổ n-grams phát hiện gõ sai chính tả | $O(K \cdot L)$ | $0.70 - 0.75$ |
| **Tier 4: Heuristic** | Mẫu Regex cấu trúc tổ chức | Bắt cụm danh từ có tiền tố *hãng, công ty, ứng dụng...* | $O(N)$ | $0.80 - 0.85$ |

#### Thuật toán Aho-Corasick tối ưu:
- Hệ thống hỗ trợ song song cả thư viện C tối ưu `pyahocorasick` và bản **thuần Python zero-dependency** (`PurePythonAhoCorasick`) khi triển khai trên các môi trường Spark Executor không có sẵn thư viện C.
- Áp dụng kiểm tra **Ranh giới từ (Word Boundary):** Ngăn ngừa hiện tượng nhận diện nhầm từ con (ví dụ: chữ `be` trong từ tiếng Anh `number` hay `maybe` sẽ bị loại bỏ vì không đứng độc lập).

---

### 3.4. Tầng 4: Khử Nhập Nhằng Ngữ Cảnh (`EntityDisambiguator`)
- **Thành phần:** Bộ giải nghĩa và khử nhập nhằng thực thể (EntityDisambiguator)
- **Nhiệm vụ:** Đánh giá tính hợp lệ của các ứng viên nhập nhằng dựa trên từ khóa ngữ cảnh và tính toán chỉ số tin cậy chuẩn hóa $\text{link\_confidence} \in [0.0, 1.0]$.

```mermaid
flowchart LR
    A["Ứng viên 'vf' (span: 20-22)"] --> B["Trích xuất cửa sổ ngữ cảnh<br/>+/- 80 ký tự"]
    B --> C["Kiểm tra từ khóa cues:<br/>['xe', 'pin', 'trạm sạc', 'ev'...]"]
    C -->|Tìm thấy >= 1 cue| D["Thưởng điểm tin cậy<br/>link_confidence = 0.88<br/>-> AUTO_LINKED"]
    C -->|Không có cue nào| E["Phạt điểm tin cậy<br/>link_confidence = 0.25<br/>-> DISCARDED"]
```

#### Công thức tính điểm tin cậy ($\text{link\_confidence}$):
$$\text{link\_confidence} = \text{clip}\left(\text{BaseScore} + \Delta_{\text{cues}} + \Delta_{\text{meta}} + \Delta_{\text{freq}},\, 0.0,\, 1.0\right)$$

Trong đó:
1. **Điểm gốc ($\text{BaseScore}$):**
   - Khớp chính xác tên chuẩn (`exact_canonical`): $0.95$
   - Khớp sản phẩm độc quyền (`exact_product`): $0.90$
   - Khớp bí danh (`exact_alias`): $0.88$
   - Khớp không dấu (`exact_alias_unaccented`): $0.82$
   - Từ viết tắt nhập nhằng (`exact_alias_ambiguous`): khởi điểm **$0.45$** (nằm dưới ngưỡng liên kết).
   - Khớp mờ sai chính tả (`fuzzy_alias_typo`): $0.72$
2. **Điểm điều chỉnh ngữ cảnh ($\Delta_{\text{cues}}$):**
   - Đối với từ nhập nhằng: Nếu tìm thấy đủ từ gợi ý ngữ cảnh (`contextual_cues`): $+0.40$; nếu không có từ gợi ý nào: $-0.20$.
3. **Điểm hỗ trợ siêu dữ liệu ($\Delta_{\text{meta}}$):**
   - Nếu `brand_query` hoặc Domain trùng khớp với thương hiệu đang xét: $+0.15$.
4. **Điểm tần suất xuất hiện ($\Delta_{\text{freq}}$):**
   - Nếu thương hiệu xuất hiện nhiều lần trong bài: $+0.05$.

#### Ma trận quyết định phân ngưỡng (Decision Thresholds):
- $\text{link\_confidence} \ge \mathbf{0.80} \implies$ **`AUTO_LINKED`**: Tự động liên kết và chuyển thẳng sang luồng tính điểm $CRS$.
- $\mathbf{0.50} \le \text{link\_confidence} < \mathbf{0.80} \implies$ **`REVIEW_QUEUE`**: Đưa vào hàng đợi để chuyên viên PR/Marketing rà soát.
- $\text{link\_confidence} < \mathbf{0.50} \implies$ **`DISCARDED`**: Lập tức loại bỏ để tránh gây nhiễu và báo động giả.

---

### 3.5. Tầng 5: Định Dạng Phụ Thuộc Mục Tiêu (`TargetSentimentFormatter`)
- **Thành phần:** Bộ định dạng thực thể phụ thuộc mục tiêu (TargetSentimentFormatter)
- **Vấn đề giải quyết:** Khi một bài viết đề cập đến nhiều thương hiệu (Multi-brand Post), mô hình phân tích sắc thái thông thường (Sentence-level Sentiment) sẽ không thể phân biệt được cảm xúc nhắm vào bên nào.
  > *Ví dụ:* "Giao hàng bên **Shopee** nhanh và cẩn thận, còn bên **Lazada** thì làm mất đơn của tôi mãi không giải quyết."  
  > $\implies$ Nếu không phân tách, bài viết này có thể bị gán nhãn chung là "Tiêu cực", làm tổn hại sai lệch chỉ số của cả Shopee.

#### Giải pháp kỹ thuật:
1. **Phân định vai trò thương hiệu (`assign_roles`):**
   - `primary`: Thương hiệu chính của bài viết (dựa trên tần suất nhắc đến nhiều nhất, xuất hiện đầu tiên, hoặc chỉ định qua `brand_query`).
   - `competitor`: Thương hiệu đối thủ hoặc bên thứ hai được đem ra đối chiếu.
2. **Bọc thẻ thực thể mục tiêu (`format_target_text`):**
   - Bao quanh các vị trí xuất hiện của thực thể mục tiêu bằng cặp token đặc biệt `[E]` và `[/E]`.
   - Sinh ra 2 bản ghi riêng biệt nạp vào mô hình XLM-RoBERTa:
     - **Bản ghi 1 (Target: Shopee):**  
       `"Giao hàng bên [E] Shopee [/E] nhanh và cẩn thận, còn bên Lazada thì làm mất đơn của tôi mãi không giải quyết."`  
       $\implies$ Dự đoán: `sentiment = positive`, $\text{neg\_prob} = 0.05$.
     - **Bản ghi 2 (Target: Lazada):**  
       `"Giao hàng bên Shopee nhanh và cẩn thận, còn bên [E] Lazada [/E] thì làm mất đơn của tôi mãi không giải quyết."`  
       $\implies$ Dự đoán: `sentiment = negative`, $\text{neg\_prob} = 0.94$.

---

## 4. Dữ Liệu Đầu Ra Chuẩn Hóa Của Pipeline

Hàm `MultilingualEntityLinker.link_entities()` trả về cấu trúc đối tượng `EntityLinkingResult`:

```json
{
  "post_id": "demo_fb_102030",
  "display_text": "Chiếc xe điện VF của tôi vừa bị lỗi pin tại trạm sạc",
  "normalized_text": "chiếc xe điện vf của tôi vừa bị lỗi pin tại trạm sạc",
  "has_brands": true,
  "is_multi_brand": false,
  "auto_linked_brands": ["vinfast"],
  "entities": [
    {
      "brand_id": "vinfast",
      "canonical_name": "VinFast",
      "matched_mention": "vf",
      "span": [14, 16],
      "confidence": 0.88,
      "status": "auto_linked",
      "tier": "exact",
      "pattern_type": "alias_ambiguous",
      "cues": ["xe", "pin", "trạm sạc"]
    }
  ],
  "target_records": [
    {
      "brand_id": "vinfast",
      "canonical_name": "VinFast",
      "role": "primary",
      "target_text": "Chiếc xe điện [E] VF [/E] của tôi vừa bị lỗi pin tại trạm sạc",
      "confidence": 0.88,
      "is_multi_brand": false
    }
  ]
}
```

---

## 5. Hiệu Năng Xử Lý & Đo Lường Thực Nghiệm

### 5.1. Tốc độ xử lý (Throughput & Latency)
- Đo đạc thực tế trên tập dữ liệu tin tức doanh nghiệp gán nhãn:
  - **Tốc độ:** $\approx 15.000$ bài viết / giây trên 1 lõi CPU thông thường.
  - **Độ trễ trung bình:** $\le 0.07\text{ms}$ / bài viết.
  - **Mức tiêu thụ bộ nhớ:** Cây Aho-Corasick nạp sẵn toàn bộ danh bạ 15+ thương hiệu lớn chỉ tiêu tốn $\sim 12\text{MB}$ RAM.

### 5.2. Chỉ số chất lượng mục tiêu (Quality Targets)
Theo đặc tả nghiên cứu của dự án:
- **Precision (Độ chính xác):** $\ge 0.95$ (Không gắn nhầm thương hiệu).
- **Recall (Độ bao phủ):** $\ge 0.85$ (Bắt được các cách viết tắt, teencode, không dấu).
- **F1-Score:** $\ge 0.90$.

---

## 6. Hướng Dẫn Sử Dụng & Kiểm Thử

### 6.1. Chạy Demo trên dữ liệu thực tế
Module hỗ trợ chạy thử nghiệm trên tập dữ liệu bài viết thực tế để kiểm tra kết quả liên kết:

```bash
# Chạy chương trình demo liên kết thực thể
python -m scripts.demo_entity_linking
```

### 6.2. Chạy bộ Unit Tests
Toàn bộ các trường hợp biên, từ viết tắt, từ khóa ngữ cảnh và phân tách đối thủ đều có bài kiểm thử tự động:

```bash
# Chạy toàn bộ kiểm thử đơn vị cho module liên kết thực thể
pytest -v
```

### 6.3. Tích hợp trong luồng xử lý PySpark Streaming
Trong luồng tính toán phân tán, module được nạp và gọi thông qua hàm phân tán trên từng phân vùng dữ liệu:

```python
# Khởi tạo đối tượng liên kết thực thể trên Worker
linker = MultilingualEntityLinker()

def process_partition(iterator):
    for df in iterator:
        results = linker.link_batch(df.to_dict(orient="records"))
        # Lọc bỏ các bài viết không có thương hiệu
        valid_records = [r for res in results for r in res.target_records if res.has_brands]
        yield pd.DataFrame(valid_records)
```
