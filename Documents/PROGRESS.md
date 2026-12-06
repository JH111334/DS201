# DS201 · Tiến độ thống nhất

DS201 nhận ảnh và câu hỏi tiếng Việt, tìm bằng chứng về đối tượng văn hóa trong Wiki40, rồi trả lời kèm nguồn hoặc từ chối khi thiếu căn cứ. Ảnh là tín hiệu truy xuất chính, đặc biệt với câu hỏi chung như “Đây là gì?”. B2 Flat RAG là baseline chính. B3 Graph RAG mở rộng bằng chứng từ cùng danh sách ứng viên. [Phạm vi](DECISIONS.md) · [Giao thức đánh giá](EXPERIMENTS.md) · [Kế hoạch chạy](CHOT-PIPELINE-VA-KE-HOACH-CHAY.md)

| Hạng mục | Đã xác minh | Việc đang chờ |
|---|---|---|
| A1 · Corpus và ảnh | Wiki40 có 40 bài, 1.133 section, 5.629 chunk canonical, 475 ảnh decode được và 496 occurrence. Gói bổ sung 1.381 bài đã đối chiếu 5.032/5.032 tệp. | Khóa gallery canonical và quyền ảnh cho phạm vi full. Đối chiếu theo ID nếu dùng bản clean thay bundle Wiki40 đang ghim. |
| A2 · Viet Cultural VQA | Split gốc có 135.645 câu. Kiểm 60/60 query pilot và scorer trên 20.343 nhãn validation. Tách câu hỏi và split khỏi answer refs dùng để chấm. | Xử lý 455 nhóm SHA ảnh trùng xuyên split toàn tập và audit near-duplicate trước khi dùng split để fit hay benchmark full. Qrels retrieval vẫn `HOLD`. |
| B0 Closed và B1 BM25 | Chấm lại 120/120 prediction đã có trên cùng 60 câu validation. EM của hai lượt là 0%. Token F1 lần lượt 15,98% và 10,74%. | Khóa checkpoint, prompt, decode và scorer cho lượt đối chứng tiếp theo. |
| Embedding và B2 retrieval | Nhập cache thật, dựng và nạp lại index Wiki40. Replay tại K=5, 10, 15, 20 khớp byte với lượt trước. Index full đã dựng ở staging. | Canary encode từ pixel validation ngoài gallery bằng encoder khớp index. Phạm vi full cần quyết định xử lý 115 asset thiếu vector. |
| B2 Flat và B3 Graph | Cùng shortlist đã qua kiểm tra đóng gói evidence. Trong 2 ca replay, Graph đổi bằng chứng ở 1 ca và dùng lại Flat ở 1 ca. Loader runner đã nhận cả hai gói evidence. | Gói graph clean và loader. Runner Stage 2 cần chạy với renderer/tokenizer thật và sinh dự đoán cho cả hai nhánh. |
| Host và VQA đối chứng | Đã chốt thứ tự B2 Flat → B3 Graph → thử từng encoder. Chấm chung trên Viet Cultural VQA bằng Normalized EM và Token F1. | Nghiệm thu hai tầng online, sau đó so sánh theo cặp trên validation và khóa cấu hình trước test. Model/compute giữ `HOLD` tới khi qua các gate hiện hành. |

## Đầu mối bàn giao

- **Đầu mối truy xuất** giữ kênh truy vấn, embedding, indexing, xếp hạng và hợp đồng `candidates.jsonl`. Việc kế tiếp là canary từ ảnh mới và đối chiếu với index Wiki40.
- **Minh** giữ chunking, entity và graph offline. Đầu ra chờ review gồm export clean, diff ID, nguồn quote, quyết định giữ/loại cạnh và receipt chạy qua loader.
- **Huỳnh Khang** giữ generator, Flat RAG và Graph RAG. Việc kế tiếp là ghim runner/renderer và xuất trace evidence cùng prediction từ hai nhánh.

## Tài liệu và bằng chứng

- [Trạng thái từng luồng](PIPELINE-STATUS.md) ghi đầu vào, đầu ra, cấu hình đã kiểm và điều kiện nghiệm thu.
- [Trạng thái embedding/index](B2-EMBEDDING-INDEX-STATUS.md) giữ số hàng, phạm vi sử dụng, lệnh tái lập và checksum.
- [Kiểm chứng A1/A2](VERIFICATION-20261121.md) · [Kiểm đường hệ thống R2](VERIFICATION-STATUS-20261121-R2.md) · [Biên nhận pilot nguồn](https://github.com/JH111334/DS201/blob/c08c8d24b78c5184f06a1de5272139dbf636c289/Documents/PILOT-RECEIPT-20261121.json) · [Biên nhận Flat–Graph](B2-VQA-REPLAY-RECEIPT.json).
- [Bản phát hành mã B2](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/commit/794c8fbf79cd17049a62c5723590721ad635ca75) chứa importer, index và CLI replay.

[Data card và mirror](../data/DATA-CARD.md) · [Quy tắc làm việc chung](COLLABORATION.md) · [Tiến độ trước khi hợp nhất](https://github.com/JH111334/DS201/blob/c6fae6ca1e8a52a92131c45123d4d231495d5759/Documents/PROGRESS.md)
