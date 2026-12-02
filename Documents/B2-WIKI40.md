# B2 Wiki40

B2 nhận ảnh và câu hỏi tiếng Việt, trả danh sách bài, ảnh, occurrence và đoạn nguồn cho Flat RAG. Graph RAG dùng cùng candidate pool để so sánh lớp mở rộng đồ thị. [Phạm vi DS201](../README.md#topic) · [Dữ liệu](../data/DATA-CARD.md)

## Cấu hình ban đầu

- Lọc ảnh trùng SHA-256 với ảnh query trước khi chọn tối đa 10 ảnh duy nhất. Giữ mọi occurrence. Xếp ảnh theo cosine rồi theo asset ID khi hòa điểm.
- Gộp tối đa 3 cặp bài và revision. Điểm bài là điểm ảnh cao nhất. BGE-M3 chọn đoạn trong section đã truy được. Câu hỏi nhận diện chung dùng thứ tự đoạn canonical.
- Sweep K ảnh 5, 10, 15 và 20 trên validation với cùng generator, tối đa 3 bài và cùng budget. Khóa K trước test. Evidence v2 tối đa 4 đoạn và 1.024 token tính cả nhãn theo renderer của runner.

## Đã xác minh

- Wiki40 có 475 ảnh đọc được, 496 occurrence, 40 bài, 1.133 section, 5.629 chunk canonical và 3 ảnh query validation thuộc gói handoff. Sáu ảnh gallery đổi kích thước sau khi áp dụng EXIF.
- Replay CPU xác nhận lọc self-match và schema `candidates.jsonl` ở bốn mức K. Cache pilot có 2.029 vector BGE dẫn xuất, nối qua block nguồn tới 5.340 chunk canonical. SigLIP và SigLIP2 dùng index riêng khi đổi checkpoint.
- Đường nạp cache canonical đã kiểm bằng vector tổng hợp và dữ liệu ID thật. Luồng encode ảnh query mới, runner VQA và Kaggle đang chờ nghiệm thu. [Biên nhận đã lọc](B2-WIKI40-RECEIPT.json)

## Bàn giao tiếp theo

| Đầu vào | Mục còn thiếu |
|---|---|
| Index Wiki40 canonical | Vector ảnh và chunk, row IDs, pin checkpoint, processor/tokenizer, checksum và canary query từ pixel ngoài gallery |
| Flat RAG | Runner VQA v2 đã ghim, renderer và hàm đếm token, cùng trace nạp evidence từ B2 |
| Graph RAG | Export graph clean, loader, ánh xạ ID canonical và biên nhận kiểm quote, phạm vi cạnh |

Đặc tả chi tiết, mã B2, schema và mẫu replay nằm trong gói Drive. Gói giữ quyền hiện hành của DS201FINAL. [Gói B2 Wiki40](https://drive.google.com/file/d/1lzngEGBgK6Dgi5sWm7zoG43m32VEgMVi/view?usp=drivesdk)
