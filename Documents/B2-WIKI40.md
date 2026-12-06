# B2 Wiki40

B2 nhận ảnh và câu hỏi tiếng Việt, trả danh sách bài, ảnh, occurrence và đoạn nguồn cho Flat RAG. Graph RAG dùng cùng candidate pool để so sánh lớp mở rộng đồ thị. [Phạm vi DS201](../README.md#topic) · [Dữ liệu](../data/DATA-CARD.md)

## Cấu hình ban đầu

- Lọc ảnh trùng SHA-256 với ảnh query trước khi chọn tối đa 10 ảnh duy nhất. Giữ mọi occurrence. Xếp ảnh theo cosine rồi theo asset ID khi hòa điểm.
- Gộp tối đa 3 cặp bài và revision. Điểm bài là điểm ảnh cao nhất. BGE-M3 chọn đoạn trong section đã truy được. Câu hỏi nhận diện chung dùng thứ tự đoạn canonical.
- Sweep K ảnh 5, 10, 15 và 20 trên validation với cùng generator, tối đa 3 bài và cùng budget. Khóa K trước test. Evidence v2 tối đa 4 đoạn và 1.024 token tính cả nhãn theo renderer của runner.

## Đã xác minh

- Wiki40 có 475 ảnh đọc được, 496 occurrence, 40 bài, 1.133 section, 5.629 chunk canonical và 3 ảnh query validation thuộc gói handoff. Sáu ảnh gallery đổi kích thước sau khi áp dụng EXIF.
- Replay CPU xác nhận lọc self-match và schema `candidates.jsonl` ở bốn mức K. Cache pilot có 2.029 vector BGE dẫn xuất, nối qua block nguồn tới 5.340 chunk canonical. SigLIP và SigLIP2 dùng index riêng khi đổi checkpoint.
- Index canonical Wiki40 đã dựng lại từ ZIP embedding bàn giao và cho replay khớp byte. Index full ở staging. Encode ảnh query mới và runtime VQA còn chờ nghiệm thu. [Trạng thái embedding/index](B2-EMBEDDING-INDEX-STATUS.md)

## Bàn giao tiếp theo

| Đầu vào | Mục còn thiếu |
|---|---|
| Truy vấn ảnh mới | Canary từ pixel ngoài gallery và witness checkpoint/processor/tokenizer khớp index canonical đã kiểm |
| Flat RAG | Runner VQA v2 đã ghim, renderer và hàm đếm token, cùng trace nạp evidence từ B2 |
| Graph RAG | Export graph clean, loader, ánh xạ ID canonical và biên nhận kiểm quote, phạm vi cạnh |

Đặc tả chi tiết, mã B2, schema và mẫu replay nằm trong gói Drive. Gói giữ quyền hiện hành của DS201FINAL. [Gói B2 Wiki40](https://drive.google.com/file/d/1lzngEGBgK6Dgi5sWm7zoG43m32VEgMVi/view?usp=drivesdk)

## Đối chứng Flat và Graph

Kiểm từ cùng shortlist của B2 cho hai nhánh evidence v2. Một ca Graph đổi đoạn và một ca quay về Flat. Replay lần hai khớp byte. Từ 12.768 quyết định, 89 cạnh được rules đánh dấu hỗ trợ đã khớp quote qua chunk dẫn xuất, section và block canonical. Kiểm kỹ thuật dùng vector cache và hàm đếm token fixture. [Biên nhận](B2-VQA-REPLAY-RECEIPT.json)

Thứ tự thực nghiệm là Flat B2, Graph B3 rồi thử encoder phù hợp với bài toán và tiếng Việt. Graph ghim cùng shortlist, mở một hop và giới hạn 12 mệnh đề. Hai nhánh giữ cùng split VQA, generator, prompt, decoding, tối đa 4 đoạn và 1.024 token evidence. Chấm Normalized EM và Token F1 theo cặp bằng [scorer A2](../scripts/score_vqa.py). Giữ answer refs ở evaluator. Lượt VQA đang chờ ảnh validation được encode mới và runner v2 chạy với renderer thật. [Trạng thái các luồng](PIPELINE-STATUS.md) [mKG-RAG](https://arxiv.org/abs/2508.05318) · [SigLIP2](https://arxiv.org/abs/2502.14786)

[Core B2 v2](https://drive.google.com/file/d/1g-_kKndDZ8Qs6F68u5oUdojBGkRxwJ0R/view?usp=drivesdk) chứa module, scripts, config, schema, tests và validator đã kiểm. [Kho khôi phục ZIP](https://drive.google.com/drive/folders/1ecHKB6WIMEWyb1SvcpNYqfEUMEB3cia3) giữ các gói đầu vào theo quyền Drive hiện hành.
