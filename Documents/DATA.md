# Dữ liệu cho truy xuất ảnh

[Đề tài](TOPIC.md) dùng [Viet Cultural VQA](../data/DATA-CARD.md) tại revision đã pin. Payload có 28.520 file, gồm 28.505 ảnh; local checksum khớp nguồn. [25 ZIP shard](../data/BUNDLES.json) đã upload và [kiểm toàn bộ byte remote](../data/MIRROR-RECEIPT.json) ở cả hai repo, 0 mismatch.

| Thành phần | Vai trò | Cần review |
|---|---|---|
| Ảnh | Gallery truy xuất | Nguồn, quyền và near-duplicate thị giác |
| Annotations VQA | Gợi ý truy vấn và ngữ cảnh văn hóa | Liên kết ảnh và độ phù hợp |
| Cultural KB | Ngữ cảnh cho RAG | Nội dung, provenance và liên kết thực thể |
| Qrels truy xuất | Chấm độ liên quan của ảnh | Chưa có gold được review |

Có 27.461 SHA-256 ảnh khác nhau và 1.044 file ảnh trùng byte. Giữ ảnh cùng checksum trong cùng nhóm khi chia train/validation/test; bổ sung kiểm near-duplicate thị giác và nhóm thực thể/nguồn trước khi chốt split. Kiểm byte không chứng minh nhãn đúng hoặc không có leakage.

Nhãn VQA không tự là qrels ảnh; không suy mọi ảnh khác là negative. Baseline dùng gallery và truy vấn đánh giá; development chỉ học từ train. Không dùng test để chọn cấu hình. Qrels và split retrieval còn HOLD; bản dữ liệu tạm chưa xóa, cleanup BLOCKED. Xem [tiến độ](PROGRESS.md).
