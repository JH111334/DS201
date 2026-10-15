# Tiến độ chung

Cập nhật ngày 15/10/2026 theo [quyết định](DECISIONS.md). Tiến độ dưới đây chỉ ghi phần nhóm đã kiểm.

| Việc | Trạng thái | Bước tiếp theo |
|---|---|---|
| Đề tài; Basic RAG → mKG-RAG | DS201: retrieval + VQA | Khóa qrels và VQA gold riêng |
| Payload | 28.520 file, 28.505 ảnh; local checksum khớp nguồn | Giữ provenance và license |
| Mirror Git LFS | UPLOAD_VERIFIED; [25 ZIP shard](../data/BUNDLES.json), 12.924.980.008 byte/repo; full remote SHA-256/size khớp cả hai repo | Dùng [receipt](../data/MIRROR-RECEIPT.json) khi đối chiếu |
| Dọn dữ liệu tạm | BLOCKED — chưa xóa; checkout chỉ giữ LFS pointers | Hoàn tất cleanup |
| Trùng ảnh | 1.044 file trùng SHA-256; 27.461 checksum ảnh khác nhau | Group split theo SHA; near-duplicate thị giác NOT_RUN |
| Nhóm ba người | JH111334, khanghl, choeee766 | Chia việc trong issue |
| Source, tests, scripts, CI | Không có trong repo chung | Chỉ bổ sung theo quyết định tiếp theo |
| Qrels / split retrieval | HOLD | Review query–gallery và leakage |
| Baseline / development / benchmark | Chưa chạy; model/compute HOLD | Chốt dữ liệu và cách chấm |

[Data card](../data/DATA-CARD.md) giữ chi tiết. Kiểm checksum chứng minh byte khớp nguồn và hai remote; chưa chứng minh retrieval quality.

14/10: CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. Hai PDF root có Tiền xử lý/Modeling/Metrics, input/output. Cleanup retry vẫn bị automatic review chặn, 0 file xóa. VQA gold/scorer/model/compute HOLD.


15/10 — PUBLISH-ISOLATION-005: overhaul tài liệu hoàn tất theo scope DS201; [PDF DS201](Pipelines/DS201-PIPELINE.pdf) giữ nguyên byte và trình bày gốc. Repo chỉ giữ pipeline môn này; [CS406](https://github.com/JH111334/CS406) tách riêng. Thành viên và CONTRIBUTING đã chuyển đúng nơi, guidance ở COLLABORATION, root không chứa AGENTS. Không đổi LFS/license/mirror receipt hoặc trạng thái benchmark/HOLD. Đồng bộ origin/main theo chỉ thị người dùng; không có model/compute mới.
