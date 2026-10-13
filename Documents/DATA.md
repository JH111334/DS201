# Dữ liệu cho truy xuất ảnh

Nguồn được chọn cho [đề tài](TOPIC.md): [Dangindev/viet-cultural-vqa](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa/tree/main). [Data card](../data/DATA-CARD.md) giữ phiên bản, quyền và trạng thái kiểm tra.

| Thành phần | Vai trò dự kiến | Cần xác minh |
|---|---|---|
| Ảnh | Gallery truy xuất | ID ổn định, nguồn, quyền và ảnh trùng |
| Câu hỏi–trả lời VQA | Gợi ý truy vấn và ngữ cảnh văn hóa | Liên kết ảnh, chất lượng và mức phù hợp |
| Qrels truy xuất | Đánh giá độ liên quan của ảnh | Nhóm xây dựng và review; chưa có |

Nhãn VQA không tự trở thành nhãn truy xuất ảnh. Cần định nghĩa tập ảnh liên quan cho từng truy vấn, không suy mọi ảnh khác là negative.

Chia train/validation/test theo ảnh, thực thể hoặc nguồn phù hợp, kiểm near-duplicate trước khi chốt. Baseline dùng gallery và truy vấn đánh giá; development chỉ học từ train. Không dùng test để chọn cấu hình. Số mẫu và split hiện UNKNOWN.

Tải hoặc phân phối lại chỉ sau khi chốt license/terms, revision, checksum và người review; [trạng thái](PROGRESS.md) ghi việc đã xác minh.
