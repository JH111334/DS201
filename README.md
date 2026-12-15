# DS201 — Truy xuất ảnh và VQA văn hóa Việt Nam

## DS201 · Deep Learning trong Khoa học Dữ liệu

[Bảng chín cấu hình](experiment/DS201_VQA_9_Experiments.csv) và [kết quả truy xuất](experiment/retrieval/stage1_viwit_summary.csv) lấy từ final_HuynhKhang tại 14d02b1. Tại gốc repo, chạy bằng Python 3.12

~~~text
python -B scripts/replay_final.py
python -B SourceCode/ragaware_final/score_semantic.py
~~~

Lệnh đầu kiểm mã băm và chấm lại EM, Token F1 trên 20.418 câu cho B1–B3. Lệnh sau kiểm các điểm ROUGE-L và BERTScore mBERT đã lưu. Cột E5 trong bảng chín cấu hình dùng bộ mã hóa khác. Không dùng các cột đáp án trong chỉ mục hay prompt.

Truy xuất bằng chứng cho câu hỏi về ảnh văn hóa Việt Nam, rồi trả lời kèm nguồn hoặc từ chối khi thiếu bằng chứng. Repo làm việc chung của **JH111334, khanghl và Minh Phạm**.

[Pipeline DS201](DS201-PIPELINE.pdf) · [Kiến trúc](Documents/ARCHITECTURE.md) · [Dữ liệu](data/DATA-CARD.md) · [Tiến độ](Documents/PROGRESS.md)

<a id="topic"></a>

## Đề tài và hợp đồng

| Thành phần | Phạm vi DS201 |
|---|---|
| Input | Câu hỏi, ảnh câu hỏi/image ID, gallery và KB/version |
| Output | Answer hoặc từ chối, image/context IDs và nguồn/evidence |
| Đánh giá | Retrieval qrels và VQA gold/normalization/evaluator tách riêng |

1. **Baseline:** Basic RAG truy xuất ảnh/context gắn image ID và nguồn; kết hợp câu hỏi, ảnh và evidence trong VQA model cố định sau gate.
2. **Development:** adaptation mKG-RAG sau baseline. Truy xuất document → tìm/mở rộng trên graph → cùng VQA model/prompt/decode để so sánh.
3. **Đánh giá:** giữ cùng split, encoder và evidence budget; chi tiết ở [EXPERIMENTS](Documents/EXPERIMENTS.md).

Pipeline mô tả thiết kế và các phép đo theo từng phạm vi. Nhãn VQA dùng với scorer đã ghim và có vai trò riêng với qrels truy xuất. Giữ đáp án validation/test trong bộ chấm.

Đối chứng Wiki1421 gần nhất dùng 64 câu Dev và cùng CulturalPangea G1 cho Closed, Flat, Flat + Entity, Graph gốc và Graph có guard. [Kết quả B64](Documents/Wiki1421-B64/RESULTS.md) · [Runbook và mã](Documents/Wiki1421-B64/RUNBOOK.md) · [Đối chứng A96](Documents/Wiki1421-A96/RESULTS.md).

Chỉ giữ PDF đúng môn, nguyên byte và trình bày đã chốt. Repo đồng hành [CS406](https://github.com/JH111334/CS406) tách riêng; dùng chung quyết định về dữ liệu/protocol khi phù hợp, không gộp output hoặc metric hai môn.

## Kiến trúc thư mục

- SourceCode, scripts và tests chứa mã nguồn, lệnh chạy và kiểm thử.
- Documents chứa tài liệu và trạng thái. Reference giữ nguồn bên ngoài.
- configs và data giữ cấu hình, metadata và con trỏ Git LFS. Receipts giữ biên nhận lịch sử.

Nhánh `Khang` bàn giao phần nền tảng trong `SourceCode/preprocessing` và bộ kiểm thử tương ứng. Xem [hướng dẫn và báo cáo](Documents/Foundation/README.md). Các phần downstream tiếp tục theo phân công nhóm.

Báo cáo kỹ thuật nằm trong [Documents](Documents/). [Trạng thái kiểm chứng](Documents/VERIFICATION-STATUS-20261121-R2.md) có lệnh replay, mẫu tạo cục bộ và biên nhận đã lọc. Chỉ tải dữ liệu khi cần chạy kiểm định dữ liệu thật.

<a id="documents"></a>

## Tài liệu project

| Tài liệu | Nội dung |
|---|---|
| [ARCHITECTURE](Documents/ARCHITECTURE.md) | Input, xử lý, output theo từng giai đoạn |
| [DATA](Documents/DATA.md) và [data card](data/DATA-CARD.md) | Vai trò dữ liệu, provenance, split và nhãn cần review |
| [EXPERIMENTS](Documents/EXPERIMENTS.md) | Baseline/development, phép đánh giá và resource gates |
| [DECISIONS](Documents/DECISIONS.md) | Quyết định và lịch sử thay đổi |
| [PROGRESS](Documents/PROGRESS.md) | Phần đã kiểm và bước tiếp theo |
| [COLLABORATION](Documents/COLLABORATION.md) | Quy tắc làm việc chung và hướng dẫn agent |
| [THIRD_PARTY_NOTICES](Documents/THIRD_PARTY_NOTICES.md) | Nguồn phương pháp, giấy phép và attribution |
| [Wiki1421 Dev B64](Documents/Wiki1421-B64/RUNBOOK.md) | Mã và biên nhận hiện hành cho H1, Entity/Graph và năm nhánh VQA. Gói dựng G_v khóa revision. |
| [Wiki1421 Dev A96](Documents/Wiki1421-A96/RESULTS.md) | Kết quả Closed, Flat, Flat + Entity và Graph + Entity, biên nhận cùng kế hoạch chuẩn bị LoRA |

[mKG-RAG v2](https://arxiv.org/abs/2508.05318v2) và [upstream đã pin](Documents/THIRD_PARTY_NOTICES.md) là căn cứ cho hướng development, chưa là reproduction/implementation hoặc metric của nhóm. Dữ liệu dùng [Viet Cultural VQA](data/DATA-CARD.md) tại revision đã pin; quyền từng ảnh, qrels và các giới hạn giữ theo data card.

<a id="team"></a>

## Thành viên

| Thành viên | GitHub |
|---|---|
| JH111334 | [JH111334](https://github.com/JH111334) |
| khanghl | [khanghl](https://github.com/khanghl) |
| Minh Phạm | [choeee766](https://github.com/choeee766) |

Cả ba cùng làm dữ liệu, baseline và đánh giá. Phân công người phụ trách/review theo issue; không tự gán nhiệm vụ. Đọc [cách đóng góp](.github/CONTRIBUTING.md) trước khi sửa, giữ provenance và cập nhật quyết định/trạng thái khi cần.

## Giấy phép

[MIT](LICENSE) áp dụng cho phần nhóm sở hữu. Dataset, paper và nguồn bên thứ ba giữ giấy phép riêng trong [data card](data/DATA-CARD.md) và [notices](Documents/THIRD_PARTY_NOTICES.md).
