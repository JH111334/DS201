# Quyết định chung

## Phạm vi hiện hành

[Đề tài](../README.md#topic) đã có mã nguồn, cấu hình, kiểm thử, notebook và kết quả. Các giới hạn chỉ bàn giao tài liệu hoặc thư mục trống bên dưới thuộc giai đoạn khởi tạo. [Trạng thái từng mốc](PIPELINE-STATUS.md) phân biệt thử nghiệm Wiki40, kiểm định Wiki1421 và kiểm thử 20.418 câu. Việc học tiếp từ G1 đã có [biên nhận riêng](../SourceCode/ragaware_final/README.md). Các điều kiện HOLD về dữ liệu, nhãn liên quan và lượt chạy mới vẫn áp dụng theo phạm vi tương ứng.

## Nhật ký quyết định

- 13/10/2026 — `MKG-RAG-20261013`: chọn mKG-RAG làm hướng phát triển chung. Mô tả VQA ban đầu được cập nhật bởi quyết định tiếp theo.
- 13/10/2026 — `TEAM-BOUNDARY-001`: repo DS201 riêng tư, phần nhóm viết dùng MIT; Documents phẳng được viết riêng, không nhập vault hoặc Git history cá nhân.
- 13/10/2026 — `CULTURE-RETRIEVAL-002` (phân vai thay bởi COURSE-OUTPUT-003, kế tiếp `MKG-RAG-20261013`): chốt truy xuất ảnh văn hóa Việt Nam với [Viet Cultural VQA](../data/DATA-CARD.md). Làm RAG cơ bản trước, mKG-RAG sau; VQA là nguồn dữ liệu cần điều chỉnh, chưa có qrels truy xuất được xác nhận.
- 13/10/2026 — `TEAM-DOCS-DATA-002` (hiện hành, cập nhật `TEAM-BOUNDARY-001`): repo chung chỉ chứa tài liệu và dữ liệu được phép chia sẻ, không có mã nguồn, tests, scripts, CI hoặc runtime scaffold. Việc tải, dùng Git LFS và xóa bản local phải có kiểm chứng trước khi hoàn tất.

Đổi dữ liệu, split, phương pháp hoặc phép đánh giá cần ghi lý do và ảnh hưởng, rồi cập nhật các file liên quan. Giữ quyết định cũ để đọc được lịch sử.

Cập nhật 14/10/2026: payload 28.520 file, gồm 28.505 ảnh, đóng 25 ZIP shard. Nhóm đã upload và kiểm toàn bộ byte remote bằng SHA-256/size, 0 mismatch (UPLOAD_VERIFIED); xem [receipt](../data/MIRROR-RECEIPT.json). Dọn bản dữ liệu tạm còn BLOCKED, chưa xóa. Qrels/model/compute còn HOLD.

14/10/2026 - COURSE-OUTPUT-003 (hiện hành): DS201 truy xuất ảnh kết hợp VQA. Đánh giá riêng truy xuất và VQA; Basic RAG trước mKG-RAG. PDF DS201 là thiết kế. LOCAL-CLEANUP-RETRY: quyền xóa xác nhận lại nhưng automatic approval review vẫn chặn trước thực thi, local_payload_removed=false; receipt lịch sử giữ nguyên.

15/10/2026 — PUBLISH-LAYOUT-004: PDF chuyển sang Documents/Pipelines, thành viên vào Documents và CONTRIBUTING vào .github. Thay thế ngoại lệ PDF root của COURSE-OUTPUT-003; giữ lịch sử. Guidance agent chuẩn ở COLLABORATION; global host đọc theo nhu cầu. AGENTS root chỉ áp dụng migration cho repo chung, không workspace cá nhân. Native verification ghi trong audit local; chưa tuyên bố Antigravity GUI parity.

15/10/2026 — PUBLISH-ISOLATION-005 (hiện hành, bổ sung PUBLISH-LAYOUT-004): [Pipeline DS201](Pipelines/DS201-PIPELINE.pdf) mô tả thiết kế truy xuất và VQA. Giữ nguyên lịch sử Git, giấy phép, biên nhận dữ liệu và trạng thái HOLD.


15/10/2026 — SHARED-LAYOUT-006 (hiện hành, thay bố trí của PUBLISH-LAYOUT-004/005): lưu [PDF DS201](Pipelines/DS201-PIPELINE.pdf) trong Documents/Pipelines; chuyển notices vào Documents. Gộp Documents/README, TOPIC và Thành viên vào [README chung](../README.md), cập nhật mọi reader/link rồi bỏ ba bản riêng. Documents giữ kỹ thuật/định hướng/quyết định/trạng thái; Reference tách riêng cho nguồn bên ngoài. Cho phép khung SourceCode/configs/data/Reference/Reports/Receipts/scripts/tests chỉ có `.gitkeep`; đây là ngoại lệ scaffold cho TEAM-DOCS-DATA-002, chưa mở implementation/model/compute. VQA chỉ có khung ở DS201. Root AGENTS vẫn không có; LFS/license/attribution/mirror receipts giữ nguyên. Người dùng yêu cầu push từng origin/main với message đúng tên môn.

09/11/2026 — FOUNDATION-KHANG-007: mở phạm vi bàn giao [module nền tảng và bộ kiểm thử](Foundation/README.md) trên nhánh `Khang`. Quyết định giới hạn ở phần tiền xử lý được giao. Các gate cho dữ liệu, model và compute tiếp tục áp dụng.

12/11/2026 — PIPELINE-ARCHITECTURE-008: chốt kiến trúc hai phần (Baseline Flat-Hybrid RRF và Full Development Top-K Graph Search mKG-RAG). Xuất bản báo cáo [DS201-Pipeline-Module-Architecture.pdf](Pipelines/DS201-PIPELINE.pdf) và [PIPELINE-SPECIFICATION.md](Foundation/Module/PIPELINE-SPECIFICATION.md) tại thời điểm đó. Các liên kết trỏ đến bản chuẩn hiện hành. Đồng bộ main.

11/12/2026 — WIKI1421-DEV-A96: bàn giao phạm vi mã đã chạy H1, Entity, Graph và CulturalPangea trên Dev A96 theo yêu cầu chủ repo. Giữ pipeline hiện hữu của nhóm. Biên nhận và báo cáo nằm trong [Documents](Wiki1421-A96/RESULTS.md). B64, Confirm96 và continuation có cổng duyệt riêng.

11/12/2026 — WIKI1421-DEV-B64. Bàn giao mã và biên nhận B64 cùng gói dựng G_v khóa revision theo phạm vi chủ repo duyệt, kế tiếp WIKI1421-DEV-A96. B64 là mốc Dev hiện hành. Giữ snapshot và điểm A96 để đối chiếu. Giữ Graph có guard dưới dạng tùy chọn. Giữ corpus, index, graph, embedding và các cổng Confirm96/continuation. [Runbook và bằng chứng](Wiki1421-B64/RUNBOOK.md).
