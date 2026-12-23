# Guideline Gán Nhãn Khủng Hoảng & Sắc Thái (`v1`)

## 1. Quy tắc gán nhãn độc lập
* Mỗi người gán nhãn (`A`, `B`, ...) làm việc trên file riêng (`annotator_A.csv`, `annotator_B.csv`) dựa trên nội dung trong `blind_samples.csv`.
* **Tuyệt đối không** xem nhãn của người còn lại và **không** dùng gợi ý của AI trong quá trình gán.
* Điền ngày gán theo định dạng `YYYY-MM-DD` vào cột `annotated_at`.
* Với các cột đa nhãn (`emotion`, `crisis_type`), phân tách nhiều nhãn bằng dấu `|` (ví dụ: `anger|disgust`, `legal|financial_risk`). Để trống nếu không có nhãn khủng hoảng nào.

---

## 2. Sắc thái (`sentiment` — chọn đúng 1 nhãn)
* `negative`: Chỉ trích, phàn nàn, cảnh báo rủi ro, tin xấu, điều tra, tẩy chay, sụt giảm uy tín/tài chính.
* `neutral`: Tin tức trung lập, thông báo kỹ thuật, hỏi đáp thông tin không mang thái độ khen/chê rõ rệt.
* `positive`: Khen ngợi, đánh giá tốt, ra mắt sản phẩm/thành tựu tích cực.

---

## 3. Cảm xúc (`emotion` — đa nhãn)
`anger` | `disgust` | `fear` | `sadness` | `joy` | `surprise` | `neutral`

---

## 4. Nhóm khủng hoảng (`crisis_type` — đa nhãn, 12 nhãn chuẩn)
| Mã nhãn | Tên tiếng Việt | Tiêu chí nhận diện & phân biệt |
| :--- | :--- | :--- |
| `product_safety` | An toàn sản phẩm | Cháy nổ, lỗi gây nguy hiểm sức khỏe/tính mạng, thu hồi xe/thiết bị vì mất an toàn. |
| `fraud` | Gian lận / Lừa đảo | Lừa đảo, giả mạo, chiếm đoạt tài sản, bán hàng giả/lừa người dùng. |
| `data_breach` | Rò rỉ dữ liệu | Lộ thông tin cá nhân, hack hệ thống, mất dữ liệu khách hàng/mật khẩu. |
| `legal` | Pháp lý / Kiện tụng | Khởi tố, điều tra cơ quan chức năng, phạt hành chính, vi phạm pháp luật, kiện tụng. |
| `executive_scandal` | Bê bối lãnh đạo | Bê bối cá nhân/phát ngôn/đạo đức của CEO, ban điều hành, lãnh đạo cấp cao. |
| `discrimination` | Phân biệt đối xử | Kỳ thị vùng miền, giới tính, sắc tộc, đối xử bất công với khách hàng/nhân viên. |
| `ethics_env` | Đạo đức & Môi trường | Xả thải, ô nhiễm, vi phạm đạo đức kinh doanh, bóc lột lao động. |
| `operational` | Vận hành / Sự cố hệ thống | Sập server, gián đoạn dịch vụ, lỗi hệ thống diện rộng, đình trệ giao nhận/thanh toán. |
| `product_quality` | Chất lượng sản phẩm | Sản phẩm lỗi kỹ thuật, kém bền, hỏng hóc (nhưng **không** gây nguy hiểm an toàn tính mạng). |
| `customer_service` | Chăm sóc khách hàng | Thái độ nhân viên kém, tổng đài không hỗ trợ, chậm giải quyết khiếu nại/hoàn tiền. |
| `pricing` | Giá cả / Phí dịch vụ | Tăng phí bất hợp lý, thu phí ẩn, ép giá, thay đổi chính sách giá gây bức xúc. |
| `financial_risk` | Rủi ro tài chính | Lao dốc cổ phiếu, lỗ nặng, vỡ nợ, mất thanh khoản, bị hạ xếp hạng tín nhiệm. |

---

## 5. Ngưỡng đồng thuận & vòng lặp chỉnh sửa
* Dùng `scripts/compute_iaa_kappa.py` tính **Cohen's kappa** (2 người) hoặc **Fleiss' kappa** (>= 3 người) riêng cho từng nhãn.
* Mốc tham khảo: `>= 0.60` chấp nhận được, `>= 0.80` cao.
* Nếu có nhãn `< 0.60`: tổng hợp các ca bất đồng trong `adjudication_v1.csv`, cập nhật định nghĩa/ví dụ phân biệt thành `guideline_v2.md`, gán lại một vòng mới và **giữ nguyên kết quả vòng `v1`** để đối chiếu.
