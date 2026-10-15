# Tiền xử lý — Modeling — Metrics của DS201

Tiền đề: [TOPIC](../README.md#topic), [dữ liệu](DATA.md) và [đánh giá](EXPERIMENTS.md). [Pipeline DS201](../DS201-PIPELINE.pdf) là PDF gốc, giữ nguyên nội dung và trình bày; chưa có code hoặc benchmark.

| Giai đoạn | Input | Xử lý | Output |
|---|---|---|---|
| Tiền xử lý | Question-image-answer, images, annotations, Cultural KB, manifest pin | Review links/quyền/gold/aliases; group duplicate/source/entity/QA paraphrase; split trước fitting | Gallery/context, query/qrels, QA split/gold/normalization riêng |
| Basic RAG + VQA | Question, ảnh câu hỏi, gallery/context và evidence budget | Retrieve evidence gắn image ID → đưa vào VQA model cố định sau gate | Answer/support hoặc từ chối; image/context IDs và nguồn |
| mKG-RAG + VQA | Cùng question/image/gallery/train | Graph theo document và alignment → document recall → graph search/expansion → cùng VQA model | Answer/support, ranked evidence và nguồn |
| Metrics | Retrieval hits + answers + held-out qrels/VQA gold/config | Retrieval và VQA metrics tách riêng; oracle image/evidence; paired cases/resources | Metric table, lỗi retrieval/answer, CI và resources |

Giữ gallery/split/encoder/K/evidence budget và VQA model/prompt/decode giữa baseline/development. Kd=10/Kg=10/l=1 là PAPER_REPORTED, chưa FINAL_USED. QM/SGG/model/resource HOLD; không cam kết VLM vừa 4 GB. Repo [CS406](https://github.com/JH111334/CS406) giữ pipeline retrieval-only riêng.


## Khung triển khai dự kiến

`SourceCode/preprocessing` chuẩn bị dữ liệu; `SourceCode/baseline` và `SourceCode/development` tách hai phương án; `SourceCode/evaluation` dùng chung evaluator contract. `SourceCode/vqa` dành riêng cho DS201 và giữ cùng model/prompt/decode khi so sánh. Config dự kiến tách baseline/development; dữ liệu chuẩn hóa và split ở data/processed, data/splits. Thư mục hiện chỉ có `.gitkeep`, chưa có implementation. [README](../README.md) phân biệt Documents, Reference, Reports và Receipts.
