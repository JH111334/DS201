# Quyết định chung

File ghi các quyết định ảnh hưởng [đề tài](TOPIC.md), dữ liệu và cách cộng tác.

- 13/10/2026 — `MKG-RAG-20261013`: chọn mKG-RAG làm hướng phát triển chung. Mô tả VQA ban đầu được cập nhật bởi quyết định tiếp theo.
- 13/10/2026 — `TEAM-BOUNDARY-001`: hai repo private, phần nhóm viết dùng MIT; Documents phẳng được viết riêng, không nhập vault hoặc Git history cá nhân.
- 13/10/2026 — `CULTURE-RETRIEVAL-002` (hiện hành, kế tiếp `MKG-RAG-20261013`): chốt truy xuất ảnh văn hóa Việt Nam với [Viet Cultural VQA](../data/DATA-CARD.md). Làm RAG cơ bản trước, mKG-RAG sau; VQA là nguồn dữ liệu cần điều chỉnh, chưa có qrels truy xuất được xác nhận.
- 13/10/2026 — `TEAM-DOCS-DATA-002` (hiện hành, cập nhật `TEAM-BOUNDARY-001`): repo chung chỉ chứa tài liệu và dữ liệu được phép chia sẻ, không có mã nguồn, tests, scripts, CI hoặc runtime scaffold. Việc tải, dùng Git LFS và xóa bản local phải có kiểm chứng trước khi hoàn tất.

Đổi dữ liệu, split, phương pháp hoặc phép đánh giá cần ghi lý do và ảnh hưởng, rồi cập nhật các file liên quan. Giữ quyết định cũ để đọc được lịch sử.

Cập nhật 14/10/2026: nguồn đã pin có 28.505 ảnh, 12,03 GiB. Người dùng xác nhận dung lượng Git LFS trả phí đủ cho hai repo (USER_CONFIRMED_AVAILABLE); payload local đã kiểm checksum và đóng 25 ZIP shard (LOCAL_BYTES_VERIFIED_UPLOAD_PENDING), upload/readback remote còn PENDING. Chỉ xóa payload local sau khi xác minh hai remote. Qrels/model/compute còn HOLD.
