# Tiến độ chung

Cập nhật ngày 14/10/2026 theo [quyết định](DECISIONS.md). Đây là tiến độ của nhóm, không dùng kết quả workspace cá nhân làm kết quả repo chung.

| Việc | Trạng thái | Bước tiếp theo |
|---|---|---|
| Đề tài ảnh văn hóa Việt Nam | Đã chốt | Giữ cùng phạm vi ở hai repo |
| RAG baseline → mKG-RAG development | Đã chốt | Chuẩn bị đánh giá baseline |
| Viet Cultural VQA | Đã pin; 28.505 ảnh, 12,03 GiB; Apache-2.0 khai báo | Review nhãn/quyền từng ảnh |
| Dung lượng Git LFS | USER_CONFIRMED_AVAILABLE cho cả hai repo | Theo dõi upload và kiểm remote |
| Chuyển dữ liệu | TRANSFER_IN_PROGRESS; checksum chưa kiểm đủ | Đóng ZIP shard, kiểm payload rồi upload |
| Nhóm ba người | JH111334, khanghl, choeee766 | Chia việc trong issue |
| Source, tests, scripts, CI | Không có trong phạm vi hiện tại | Chỉ triển khai khi có quyết định tiếp theo |
| Qrels và split | HOLD | Review query–gallery và near-duplicate |
| Baseline / development / benchmark | Chưa chạy; model/compute HOLD | Chốt dữ liệu và cách chấm |

Dung lượng trả phí do người dùng xác nhận; chưa có readback billing độc lập. Chỉ xóa payload local sau khi xác minh hai remote. Cập nhật tiến độ bằng nguồn hoặc kết quả kiểm tra; số liệu bài báo không phải kết quả nhóm.
