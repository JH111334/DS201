# Tiến độ chung

Cập nhật ngày 14/10/2026 theo [quyết định](DECISIONS.md). Tiến độ dưới đây chỉ ghi phần nhóm đã kiểm.

| Việc | Trạng thái | Bước tiếp theo |
|---|---|---|
| Đề tài; Basic RAG → mKG-RAG | Đã chốt | Chuẩn bị đánh giá baseline |
| Dữ liệu local | 28.520 file, 28.505 ảnh; checksum khớp nguồn, 0 mismatch | Giữ provenance và license |
| Đóng gói | [25 ZIP shard](../data/BUNDLES.json) dưới 512 MiB; 12.924.980.008 byte | Upload hai repo |
| Git LFS | USER_CONFIRMED_AVAILABLE | Theo dõi upload/readback |
| Chuyển dữ liệu | LOCAL_BYTES_VERIFIED_UPLOAD_PENDING | Kiểm remote trước xóa local |
| Trùng ảnh | 1.044 file trùng SHA-256; 27.461 checksum ảnh khác nhau | Group split theo SHA; near-duplicate thị giác NOT_RUN |
| Nhóm ba người | JH111334, khanghl, choeee766 | Chia việc trong issue |
| Source, tests, scripts, CI | Không có trong repo chung | Chỉ bổ sung theo quyết định tiếp theo |
| Qrels / split retrieval | HOLD | Review query–gallery và leakage |
| Baseline / development / benchmark | Chưa chạy; model/compute HOLD | Chốt dữ liệu và cách chấm |

[Data card](../data/DATA-CARD.md) giữ chi tiết. Kiểm checksum chỉ chứng minh byte dữ liệu khớp nguồn; chưa chứng minh retrieval quality. Chỉ xóa payload local sau khi xác minh hai remote.
