# Tiến độ chung

**21/11/2026 · Pilot 40 bài và 60 câu.** A1 đạt `BYTES_VERIFIED`. Đã nạp thật vào PostgreSQL 17.11 và kiểm đủ 496 liên kết ảnh–section. Bộ chấm A3 đạt self-test trên pilot và validation gốc. Đã xuất ứng viên BM25 cho đủ 60 câu, chạy Qwen2.5-VL-3B trên hai ảnh và thử đọc lại checkpoint. Hai câu đều trượt EM, một câu chạm giới hạn 32 token. Chờ kết quả trên cùng tập query để so sánh các hệ thống. [Biên nhận](PILOT-RECEIPT-20261121.json) · [Cách chạy và chấm](EXPERIMENTS.md)

**19/11/2026 · A1 metadata đạt.** Gói 40 bài `DS201_Metadata_Test_20261118.zip` đã có. DS201 validator trả `PASS_METADATA_SCOPE`. Khi kiểm byte ảnh, 12/475 asset trong lát cắt canonical lệch MIME MPO/JPEG hoặc kích thước do EXIF dù SHA khớp. [Bảng phân công](TEAM-TASK-PLAN.md) đã ghi phần còn lại của A1.

**19/11/2026.** Nhóm dùng DS201 làm repo chung cho cả hai môn theo [quyết định SHARED-REPO-009](DECISIONS.md). Đã đối chiếu canonical ingest, stack và luồng Flat–Graph ở `8e89617`. Bộ kiểm thử logic gồm 9 test đạt. [Bảng phân công](TEAM-TASK-PLAN.md) ghi phần tích hợp model và chạy pilot dữ liệu thật.

Cập nhật ngày 15/10/2026 theo [quyết định](DECISIONS.md). Tiến độ dưới đây chỉ ghi phần nhóm đã kiểm.

| Việc | Trạng thái | Bước tiếp theo |
|---|---|---|
| Đề tài; Basic RAG → mKG-RAG | DS201: retrieval + VQA | Khóa qrels và VQA gold riêng |
| Payload | 28.520 file, 28.505 ảnh; local checksum khớp nguồn | Giữ provenance và license |
| Mirror Git LFS | UPLOAD_VERIFIED; [25 ZIP shard](../data/BUNDLES.json), 12.924.980.008 byte/repo; full remote SHA-256/size khớp cả hai repo | Dùng [receipt](../data/MIRROR-RECEIPT.json) khi đối chiếu |
| Dọn dữ liệu tạm | BLOCKED — chưa xóa; checkout chỉ giữ LFS pointers | Hoàn tất cleanup |
| Trùng ảnh | 1.044 file trùng SHA-256; 27.461 checksum ảnh khác nhau | Group split theo SHA; near-duplicate thị giác NOT_RUN |
| Nhóm ba người | JH111334, khanghl, choeee766 | Chia việc trong issue |
| Nền tảng tiền xử lý | [Kiểm thử offline trên nhánh Khang](Foundation/README.md) | Review đầu ra trước tích hợp downstream |
| Qrels / split retrieval | HOLD | Review query–gallery và leakage |
| Baseline / development / benchmark | Chưa chạy; model/compute HOLD | Chốt dữ liệu và cách chấm |

[Data card](../data/DATA-CARD.md) giữ chi tiết. Kiểm checksum chứng minh byte khớp nguồn và hai remote; chưa chứng minh retrieval quality.

14/10: CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. Hai PDF root có Tiền xử lý/Modeling/Metrics, input/output. Cleanup retry vẫn bị automatic review chặn, 0 file xóa. VQA gold/scorer/model/compute HOLD.


15/10 — PUBLISH-ISOLATION-005: overhaul tài liệu hoàn tất theo scope DS201; [PDF DS201](../DS201-PIPELINE.pdf) giữ nguyên byte và trình bày gốc. Repo chỉ giữ pipeline môn này; [CS406](https://github.com/JH111334/CS406) tách riêng. Thành viên và CONTRIBUTING đã chuyển đúng nơi, guidance ở COLLABORATION, root không chứa AGENTS. Không đổi LFS/license/mirror receipt hoặc trạng thái benchmark/HOLD. Đồng bộ origin/main theo chỉ thị người dùng; không có model/compute mới.


15/10 — SHARED-LAYOUT-006: [README](../README.md) là điểm vào chung cho đề tài, tài liệu và thành viên; PDF DS201 trở lại root, nguyên byte. Notices chuyển vào Documents; Reference và khung triển khai tách đúng vai trò, chỉ dùng `.gitkeep`. Cấu trúc chưa là hệ thống chạy hoặc benchmark; toàn bộ gate dữ liệu/model/compute giữ nguyên.

09/11/2026 — [Nền tảng DS201](Foundation/README.md) có code, kiểm thử offline, hợp đồng dữ liệu và báo cáo. Phần downstream tiếp tục theo phân công nhóm.

12/11/2026 — Chốt kiến trúc hai phần (Baseline Flat-Hybrid RRF và Full Development Top-K Graph Search mKG-RAG) kế thừa DS335 SemEval v2.2. Xuất bản báo cáo [DS201-Pipeline-Module-Architecture.pdf](Reports/DS201-Pipeline-Module-Architecture.pdf) và [PIPELINE-SPECIFICATION.md](Reports/PIPELINE-SPECIFICATION.md) tại Documents/Reports. Đồng bộ main.
