# Quyết định chung

File ghi các quyết định ảnh hưởng [đề tài](../README.md#topic), dữ liệu và cách cộng tác.

**19/11/2026 — ORIGINAL-VQA-EVAL-010.** Giữ ảnh, câu hỏi, split và đáp án gốc của VietCultureVQA. Dùng Wiki crawl làm kho bằng chứng cho inference. Giai đoạn này đánh giá VQA bằng EM/F1 dựa trên đáp án gốc và ưu tiên inference. Công việc gán qrels cho kho crawl được bỏ khỏi kế hoạch. Nếu dùng loss có giám sát ở bước sau, nhãn lấy từ VietCultureVQA train. [Protocol đánh giá](EXPERIMENTS.md) và [phân công](TEAM-TASK-PLAN.md) áp dụng cho cả hai môn.

**19/11/2026 — SHARED-REPO-009.** Theo yêu cầu người dùng, DS201 là nơi trao đổi, theo dõi issue và review PR cho cả CS406 lẫn DS201. CS406 dùng Flat VQA và DS201 dùng chung nền tảng rồi thêm graph. Ghi thay đổi dùng chung một lần trong DS201. Quyết định này thay quy trình cập nhật cùng thay đổi ở hai repo. Xem [phân công](TEAM-TASK-PLAN.md) và [quy trình](COLLABORATION.md).

- 13/10/2026 — `MKG-RAG-20261013`: chọn mKG-RAG làm hướng phát triển chung. Mô tả VQA ban đầu được cập nhật bởi quyết định tiếp theo.
- 13/10/2026 — `TEAM-BOUNDARY-001`: hai repo private, phần nhóm viết dùng MIT; Documents phẳng được viết riêng, không nhập vault hoặc Git history cá nhân.
- 13/10/2026 — `CULTURE-RETRIEVAL-002` (phân vai thay bởi COURSE-OUTPUT-003, kế tiếp `MKG-RAG-20261013`): chốt truy xuất ảnh văn hóa Việt Nam với [Viet Cultural VQA](../data/DATA-CARD.md). Làm RAG cơ bản trước, mKG-RAG sau; VQA là nguồn dữ liệu cần điều chỉnh, chưa có qrels truy xuất được xác nhận.
- 13/10/2026 — `TEAM-DOCS-DATA-002` (hiện hành, cập nhật `TEAM-BOUNDARY-001`): repo chung chỉ chứa tài liệu và dữ liệu được phép chia sẻ, không có mã nguồn, tests, scripts, CI hoặc runtime scaffold. Việc tải, dùng Git LFS và xóa bản local phải có kiểm chứng trước khi hoàn tất.

Đổi dữ liệu, split, phương pháp hoặc phép đánh giá cần ghi lý do và ảnh hưởng, rồi cập nhật các file liên quan. Giữ quyết định cũ để đọc được lịch sử.

Cập nhật 14/10/2026: payload 28.520 file, gồm 28.505 ảnh, đóng 25 ZIP shard. Hai repo đã upload và kiểm toàn bộ byte remote bằng SHA-256/size, 0 mismatch (UPLOAD_VERIFIED); xem [receipt](../data/MIRROR-RECEIPT.json). Dọn bản dữ liệu tạm còn BLOCKED, chưa xóa. Qrels/model/compute còn HOLD.

14/10/2026 - COURSE-OUTPUT-003 (hiện hành): CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. Dataset/retrieval chung, VQA gold/metrics riêng DS201; Basic RAG trước mKG-RAG. Hai PDF root là thiết kế. LOCAL-CLEANUP-RETRY: quyền xóa xác nhận lại nhưng automatic approval review vẫn chặn trước thực thi, local_payload_removed=false; receipt lịch sử giữ nguyên.

15/10/2026 — PUBLISH-LAYOUT-004: PDF chuyển sang Documents/Pipelines, thành viên vào Documents và CONTRIBUTING vào .github. Thay thế ngoại lệ PDF root của COURSE-OUTPUT-003; giữ lịch sử. Guidance agent chuẩn ở COLLABORATION; global host đọc theo nhu cầu. AGENTS root chỉ áp dụng migration cho repo chung, không workspace cá nhân. Native verification ghi trong audit local; chưa tuyên bố Antigravity GUI parity.

15/10/2026 — PUBLISH-ISOLATION-005 (hiện hành, bổ sung PUBLISH-LAYOUT-004): repo DS201 chỉ giữ [PDF DS201](../DS201-PIPELINE.pdf), byte và trình bày gốc đã chốt không thay đổi; bỏ bản pipeline môn còn lại khỏi snapshot hiện hành, giữ lịch sử Git. Tài liệu hiện hành theo scope riêng, liên kết sang [CS406](https://github.com/JH111334/CS406) thay bản sao. LFS/license/mirror receipts và các gate HOLD giữ nguyên. Người dùng yêu cầu hoàn tất overhaul và đồng bộ riêng từng origin/main; không nhập history/vault cá nhân.


15/10/2026 — SHARED-LAYOUT-006 (hiện hành, thay bố trí của PUBLISH-LAYOUT-004/005): theo chỉ thị người dùng, giữ [PDF DS201](../DS201-PIPELINE.pdf) ở root, nguyên byte và trình bày; chuyển notices vào Documents. Gộp Documents/README, TOPIC và Thành viên vào [README chung](../README.md), cập nhật mọi reader/link rồi bỏ ba bản riêng. Documents giữ kỹ thuật/định hướng/quyết định/trạng thái; Reference tách riêng cho nguồn bên ngoài. Cho phép khung SourceCode/configs/data/Reference/Reports/Receipts/scripts/tests chỉ có `.gitkeep`; đây là ngoại lệ scaffold cho TEAM-DOCS-DATA-002, chưa mở implementation/model/compute. VQA chỉ có khung ở DS201. Root AGENTS vẫn không có; LFS/license/attribution/mirror receipts giữ nguyên. Người dùng yêu cầu push từng origin/main với message đúng tên môn.

09/11/2026 — FOUNDATION-KHANG-007: mở phạm vi bàn giao [module nền tảng và bộ kiểm thử](Foundation/README.md) trên nhánh `Khang`. Quyết định giới hạn ở phần tiền xử lý được giao. Các gate cho dữ liệu, model và compute tiếp tục áp dụng.

12/11/2026 — PIPELINE-ARCHITECTURE-008: chốt kiến trúc hai phần (Baseline Flat-Hybrid RRF và Full Development Top-K Graph Search mKG-RAG) kế thừa DS335 SemEval v2.2. Xuất bản báo cáo [DS201-Pipeline-Module-Architecture.pdf](../DS201-PIPELINE.pdf) và [PIPELINE-SPECIFICATION.md](Foundation/Module/PIPELINE-SPECIFICATION.md) tại thời điểm đó. Các liên kết trỏ đến bản chuẩn hiện hành. Đồng bộ main.
