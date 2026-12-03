# DS201 · Bài toán, pipeline và kế hoạch chạy đối chứng

Phạm vi triển khai đầu tiên là **Wiki40**. Nhóm đã chốt bài toán, dữ liệu vào, phân công module và cách so sánh. Hai đầu vào còn chờ nghiệm thu trước khi host là **embedding/index canonical** và **runner Online Stage 2 cho Flat RAG và Graph RAG**. [Kế hoạch thực nghiệm DS201](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/EXPERIMENTS.md) · [Trạng thái dự án](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/PROGRESS.md)

## Bài toán và kiến trúc kế thừa từ DS335

Người dùng đưa ảnh và câu hỏi tiếng Việt, có thể chưa biết ảnh nói về lễ hội, địa danh hay thực hành văn hóa nào. DS201 dùng ảnh để tìm bằng chứng trong kho bài văn hóa Việt Nam, rồi trả câu trả lời kèm nguồn hoặc từ chối khi bằng chứng thiếu. Câu hỏi cho biết điều người dùng muốn hỏi và hỗ trợ chọn đoạn khi có manh mối. [Quyết định phạm vi](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/DECISIONS.md)

Từ **DS335/SemEval v2.2**, DS201 giữ schema canonical theo bài, revision, section và block, cùng cách tách truy xuất top-K, tìm bằng chứng trên graph và đóng gói cho generator. DS201 dùng corpus Wiki40 và Viet Cultural VQA, với ảnh làm tín hiệu xếp hạng chính. Flat RAG là baseline triển khai trước. Graph RAG dùng lại cùng danh sách ứng viên để đo đóng góp của graph. [Kiến trúc nhóm kế thừa DS335](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/Foundation/Module/PIPELINE-SPECIFICATION.md)

## Luồng và module đã chốt

| Tầng | Đầu vào và đầu ra | Phụ trách và trạng thái |
|---|---|---|
| Offline · Canonical ingest | Bài Wiki và ảnh → bài, section, block, chunk, asset ảnh, occurrence và manifest | Wiki40 đã kiểm checksum, giải mã ảnh và khóa nối nguồn. |
| Offline · Chunk và graph | Văn bản có span, ảnh và occurrence → entity, relation, quote và quyết định kiểm cạnh | Minh phụ trách chunking và graph. Graph pilot đã dùng được trong replay với phạm vi bài và revision. |
| Offline · Embedding và index | Gallery và chunk canonical → vector ảnh/chữ, ánh xạ row–ID và manifest | Đầu mối truy xuất phụ trách. Đã replay từ cache pilot. Index canonical và bước encode ảnh query mới còn chờ xác minh. |
| Online Stage 1 · B2 retrieval | Ảnh và câu hỏi → `candidates.jsonl` với top 10 ảnh duy nhất, tối đa 3 bài theo revision | Đầu mối truy xuất phụ trách. Loại SHA trùng trước top-K, giữ mọi occurrence. BGE-M3 hỗ trợ chọn chunk trong section đã truy được. Đã kiểm đường chạy CPU. |
| Online Stage 2 · Flat/Graph RAG | Cùng ứng viên B2 → evidence v2 → VLM nhận ảnh, câu hỏi, đoạn nguồn và trả lời | Huỳnh Khang phụ trách. Flat lấy đoạn theo B2. Graph mở từ section của ảnh trong cùng bài và revision, rồi dùng Flat khi thiếu seed phù hợp. Đã kiểm đóng gói evidence. Runner thật còn chờ nghiệm thu. |
| Đánh giá và host | Predictions và evidence IDs → kết quả VQA theo cặp query, ca lỗi và độ trễ | Dùng scorer A2 cho cùng split. Host bắt đầu sau khi hai đầu vào nghiệm thu và cổng inference được mở. |

Hai nhánh RAG giữ cùng danh sách ứng viên, tối đa **4 đoạn khác ID và 1.024 token evidence**. Replay Wiki40 có một ca Graph đổi đoạn và một ca fallback về Flat. Bằng chứng hiện tại xác nhận luồng đóng gói bằng cache và bộ đếm thử. [Đặc tả module](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/Foundation/Module/PIPELINE-SPECIFICATION.md) · [Biên nhận Flat–Graph](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/B2-VQA-REPLAY-RECEIPT.json) · [Mã B2 đã phát hành](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/tree/aac29e94cd88765ec104ae99f03654ad97eef9c2)

## Dữ liệu và vai trò đã chốt

| Dữ liệu | Vai trò |
|---|---|
| Wiki40 | Kho tri thức cho lượt đầu. Có **40 bài, 1.133 section, 5.629 chunk canonical, 475 ảnh duy nhất và 496 occurrence**. Ba ảnh query validation đi kèm dùng để kiểm hợp đồng đầu vào. |
| Viet Cultural VQA · A2 | Nguồn ảnh truy vấn, câu hỏi và split gốc để đánh giá. Inference nhận `queries.jsonl` và `splits.json`. Evaluator giữ riêng `answer_refs.jsonl`. Retrieval qrels còn `UNKNOWN`. |
| Graph pilot của Minh | Bàn giao entity, relation, quote, alignment và quyết định kiểm cạnh. Trong gói pilot, 89 cạnh được rules đánh dấu hỗ trợ đã khớp nguồn canonical. |

[Kiểm dữ liệu Wiki40](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/B2-WIKI40-RECEIPT.json) · [Data card](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/data/DATA-CARD.md) · [Kho bàn giao đã kiểm SHA-256](https://drive.google.com/drive/folders/1ecHKB6WIMEWyb1SvcpNYqfEUMEB3cia3)

## Hai mục nghiệm thu trước khi host

1. **Embedding/index canonical** · Ghim checkpoint và processor/tokenizer. Kiểm gallery, chunk, thứ tự vector–row ID, kích thước và checksum. Chạy một canary encode từ pixel validation ngoài gallery bằng cùng cấu hình với index. [Hợp đồng B2](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/B2-WIKI40.md)
2. **Online Stage 2** · Xác minh `run_vqa.py` v2 và renderer/tokenizer thật. Chạy một query qua cả Flat và Graph, đối chiếu evidence IDs, nguồn trích, ngân sách token, cách xử lý evidence rỗng và prediction của runner. [Hợp đồng tích hợp](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/B2-WIKI40.md)

Sau nghiệm thu, host để kiểm luồng ảnh mới → câu trả lời có nguồn. Chạy **B2 Flat → B3 Graph** trước, giữ cùng query, ứng viên, generator, prompt, decoding và budget. Dùng B0 Closed và B1 BM25 làm mốc theo baseline đã chốt. Sau lượt Flat–Graph, thử từng lựa chọn encoder. Mỗi lần đổi checkpoint, tạo lại embedding cho cả gallery và query. Chấm chung trên **Viet Cultural VQA** bằng Normalized EM và Token F1 theo cặp query. Chọn cấu hình trên validation rồi khóa trước test. Proposed graph nâng cao theo sau lượt B3. [Giao thức đánh giá](https://github.com/JH111334/DS201/blob/ae38165c108088a873b1cc3abfb7e83f8e07df8a/Documents/EXPERIMENTS.md) · [Scorer A2](https://github.com/JH111334/DS201/blob/3186b86a83062f0f27b77bf38b812d654f70caad/scripts/score_vqa.py)
