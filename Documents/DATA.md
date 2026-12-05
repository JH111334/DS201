# Dữ liệu cho truy xuất ảnh

[Đề tài](../README.md#topic) dùng [Viet Cultural VQA](../data/DATA-CARD.md) tại revision đã pin. Payload có 28.520 file, gồm 28.505 ảnh; local checksum khớp nguồn. [25 ZIP shard](../data/BUNDLES.json) đã upload và [kiểm toàn bộ byte remote](../data/MIRROR-RECEIPT.json) ở cả hai repo, 0 mismatch.

**Cập nhật protocol 19/11/2026.** Cả CS406 Flat VQA và DS201 Graph VQA dùng ảnh, câu hỏi, đáp án tham chiếu và các split gốc của VietCultureVQA. Wiki bổ sung làm nguồn truy xuất. Giai đoạn đầu dành nhãn gốc cho evaluator và giữ phần crawl ngoài supervision. Dùng [protocol đánh giá hiện hành](EXPERIMENTS.md) cho các lần chạy mới. Phần mô tả bên dưới ghi lại phân vai và trạng thái trước khi đổi protocol.

| Thành phần | Vai trò | Cần review |
|---|---|---|
| Ảnh | Gallery truy xuất | Nguồn, quyền và near-duplicate thị giác |
| Annotations VQA | Query candidates CS406; question-image-answer candidates DS201 | Qrels và VQA gold/aliases review riêng |
| Cultural KB | Ngữ cảnh cho RAG | Nội dung, provenance và liên kết thực thể |
| Qrels truy xuất | Chấm độ liên quan của ảnh | Chưa có gold được review |

Có 27.461 SHA-256 ảnh khác nhau và 1.044 file ảnh trùng byte. Giữ ảnh cùng checksum trong cùng nhóm khi chia train/validation/test; bổ sung kiểm near-duplicate thị giác và nhóm thực thể/nguồn trước khi chốt split. Kiểm byte không chứng minh nhãn đúng hoặc không có leakage.

Nhãn VQA không tự là qrels ảnh; không suy mọi ảnh khác là negative. Baseline dùng gallery và truy vấn đánh giá; development chỉ học từ train. Không dùng test để chọn cấu hình. Qrels và split retrieval còn HOLD; bản dữ liệu tạm chưa xóa, cleanup BLOCKED. Xem [tiến độ](PROGRESS.md).

Phân vai 14/10: CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. QA candidates/aliases cho DS201 được review riêng; answer val/test không vào index/graph. Retrieval qrels và VQA gold là hai contract, còn HOLD.
