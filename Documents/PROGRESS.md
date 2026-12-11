# DS201 · Tiến độ thống nhất

DS201 nhận ảnh và câu hỏi tiếng Việt, tìm bằng chứng về đối tượng văn hóa trong Wiki40, rồi trả lời kèm nguồn hoặc từ chối khi thiếu căn cứ. Ảnh là tín hiệu truy xuất chính, đặc biệt với câu hỏi chung như “Đây là gì?”. B2 Flat RAG là baseline chính. B3 Graph RAG mở rộng bằng chứng từ cùng danh sách ứng viên. [Phạm vi](DECISIONS.md) · [Giao thức đánh giá](EXPERIMENTS.md) · [Kế hoạch chạy](CHOT-PIPELINE-VA-KE-HOACH-CHAY.md)

| Hạng mục | Đã xác minh | Việc đang chờ |
|---|---|---|
| A1 · Corpus và ảnh | Wiki40 có 40 bài, 1.133 section, 5.629 chunk canonical, 475 ảnh decode được và 496 occurrence. Gói bổ sung 1.381 bài đã đối chiếu 5.032/5.032 tệp. | Khóa gallery canonical và quyền ảnh cho phạm vi full. Đối chiếu theo ID nếu dùng bản clean thay bundle Wiki40 đang ghim. |
| A2 · Viet Cultural VQA | Split gốc có 135.645 câu. Kiểm 60/60 query pilot và scorer trên 20.343 nhãn validation. Tách câu hỏi và split khỏi answer refs dùng để chấm. | Xử lý 455 nhóm SHA ảnh trùng xuyên split toàn tập và audit near-duplicate trước khi dùng split để fit hay benchmark full. Qrels retrieval vẫn `HOLD`. |
| B0 Closed và B1 BM25 (Qwen Pilot-60) | Chấm lại 120/120 prediction đã có trên cùng 60 câu validation (`Qwen2.5-VL-3B-Instruct`). EM `0%`, Token F1 lần lượt `15,98%` và `10,74%`. Bản `base-test` full đã tải dự đoán chờ chạy `score_vqa.py`; adapter LoRA đã sẵn sàng và `lora-test` đang chạy. | Hoàn tất `score_vqa.py` cho `base-test` và `lora-test` trên toàn tập để đối chiếu với `CulturalPangea-7B` (`Qwen full-test` chưa có điểm chốt). |
| Non-graph Generator (CulturalPangea-7B Full Test) | Hoàn tất đối chứng `base-test` vs `lora-test` trên toàn tập A2 Test (`20.418` câu, `4.284` ảnh, `track=closed`; LoRA BF16 A100 `r=16, alpha=32`, che câu nhắc `-100`, `5.931` bước, loss `1,5503 -> 0,7039`). Base EM `0,00%`, F1 `13,44%`, trung vị `8.488,4 ms`; LoRA EM `7,70%` (`+1.572` câu), F1 `47,73%` (`+34,28 pp`, CI `[+33,89; +34,69]`), từ chối `0,00%`, trung vị `1.846,4 ms` (nhanh hơn `4,60x`). Nhóm ảnh độc lập SHA-256 (`19.392` câu) đạt LoRA F1 `47,64%`. | Đẩy `rankings` B2 Flat và B3 Graph vào runner VQA để giải quyết nhóm `hard` (`42,81%`) và `analysis` (`42,12%`). |
| Stage-1 Encoders (`Vi-WIT-M2KR`, `10k/1k/1k`, `50k` passages, `829` cụm) | Khóa bảng đối chứng `7` biến thể: `D2-JinaCLIPv2` (`EVA02-ViT + XLM-R 1024D`, $\alpha=0,70$) đạt `R@1=6,50%`, `R@5=15,80%`, `R@10=20,80%`, `MRR@10=0,10440` (`P50=211,30 ms`, `5,80 GiB`), vượt `Q3-ViQM-R8-PhoBERT` (`R@10=11,70%`, đỉnh `13,70%`, `MRR@10=0,05559`), `Q4-ViVLM-LoRA` (`Vintern-1B LoRA`, `R@10=7,53%`), `M3-BGE-VL-MLLM` (`4,90%`) và `B0-BM25` (`0,40%`). Đã dựng `H1-Hybrid-RRF` trên `Wiki1421` (`1.421` bài, `34.977` đoạn). | Ghép trực tiếp ứng viên từ `D2-JinaCLIPv2` / `H1-Hybrid-RRF` sang nhánh `B2 Flat` và `B3 mKG-RAG` trên toàn tập VQA đã duyệt. |
| Embedding và B2 retrieval | Nhập cache thật, dựng và nạp lại index Wiki40. Replay tại K=5, 10, 15, 20 khớp byte với lượt trước. Index full đã dựng ở staging. | Canary encode từ pixel validation ngoài gallery bằng encoder khớp index. Phạm vi full cần quyết định xử lý 115 asset thiếu vector. |
| B2 Flat và B3 Graph | Cùng shortlist đã qua kiểm tra đóng gói evidence. Trong 2 ca replay, Graph đổi bằng chứng ở 1 ca và dùng lại Flat ở 1 ca. Loader runner đã nhận cả hai gói evidence. | Gói graph clean và loader. Runner Stage 2 cần chạy với renderer/tokenizer thật và sinh dự đoán cho cả hai nhánh. |
| Host và VQA đối chứng | Đã chốt thứ tự B2 Flat → B3 Graph → thử từng encoder. Chấm chung trên Viet Cultural VQA bằng Normalized EM và Token F1. | Nghiệm thu hai tầng online, sau đó so sánh theo cặp trên validation và khóa cấu hình trước test. Model/compute giữ `HOLD` tới khi qua các gate hiện hành. |
| Wiki1421 Dev B64 | H1 và cache Jina hoàn tất trên RTX PRO 6000. VQA G1 sinh 320 đáp án và chấm năm nhánh so với A2. | Graph có guard vẫn là tùy chọn. Gói dựng G_v đã khóa hai revision. Continuation LoRA chờ release riêng. [Kết quả và biên nhận](Wiki1421-B64/RESULTS.md). |
| Wiki1421 Dev A96 | H1, Entity, Graph và CulturalPangea G1 đã hoàn tất trên Dev. Closed 54,25%, Flat 41,71%, Flat + Entity 39,45% và Graph + Entity 40,86% Token F1. | Duyệt độ đủ của đoạn evidence và kiểm ngoài mẫu hiệu chỉnh trước khi mở continuation. [Kết quả và KTC](Wiki1421-A96/RESULTS.md). |

## Đầu mối bàn giao

- **Đầu mối truy xuất** giữ kênh truy vấn, embedding, indexing, xếp hạng và hợp đồng `candidates.jsonl`. Việc kế tiếp là canary từ ảnh mới và đối chiếu với index Wiki40.
- **Minh** giữ chunking, entity và graph offline. Đầu ra chờ review gồm export clean, diff ID, nguồn quote, quyết định giữ/loại cạnh và receipt chạy qua loader.
- **Huỳnh Khang** giữ generator, Flat RAG và Graph RAG. Việc kế tiếp là ghim runner/renderer và xuất trace evidence cùng prediction từ hai nhánh.

## Tài liệu và bằng chứng

- [Trạng thái từng luồng](PIPELINE-STATUS.md) ghi đầu vào, đầu ra, cấu hình đã kiểm và điều kiện nghiệm thu.
- [Trạng thái embedding/index](B2-EMBEDDING-INDEX-STATUS.md) giữ số hàng, phạm vi sử dụng, lệnh tái lập và checksum.
- [Kiểm chứng A1/A2](VERIFICATION-20261121.md) · [Kiểm đường hệ thống R2](VERIFICATION-STATUS-20261121-R2.md) · [Biên nhận pilot nguồn](https://github.com/JH111334/DS201/blob/c08c8d24b78c5184f06a1de5272139dbf636c289/Documents/PILOT-RECEIPT-20261121.json) · [Biên nhận Flat–Graph](B2-VQA-REPLAY-RECEIPT.json).
- [Wiki1421 B64](Wiki1421-B64/RUNBOOK.md) dẫn tới mã, launcher, biên nhận năm nhánh và gói dựng G_v.
- [Wiki1421 A96](Wiki1421-A96/RUNBOOK.md) dẫn tới gói mã H1, Entity và Graph, nguồn runtime và biên nhận VQA.

[Data card và mirror](../data/DATA-CARD.md) · [Quy tắc làm việc chung](COLLABORATION.md) · [Tiến độ trước khi hợp nhất](https://github.com/JH111334/DS201/blob/c6fae6ca1e8a52a92131c45123d4d231495d5759/Documents/PROGRESS.md)

## Tài nguyên trình bày, báo cáo và Demo UI

- [Giao diện Demo 3 cột ngoại tuyến DS201](../SourceCode/app.py) (`Query` · `Top-K ảnh` · `Bảng chứng từ toàn vẹn` + tab số liệu xác minh Stage-1/Stage-2).
- [Thư mục Presentation & Report trên Google Drive](https://drive.google.com/drive/folders/1bkDJyI12ETIUTr9RMRrKNvJBWIrU7vZv) (`Anyone with the link can edit`).
- [Canva Slides DS201 (10 trang)](https://www.canva.com/design/DAHdEg9c2UQ/edit) (`DS201_Presentation_Verified.pdf`).
- [Overleaf IEEE LaTeX DS201 (nhập trực tiếp qua ZIP công khai)](https://www.overleaf.com/docs?snip_uri=https%3A%2F%2Fdrive.usercontent.google.com%2Fdownload%3Fid%3D1vKkKo7fnWudEPNVtZkVq7shzO2rBSegy%26export%3Ddownload%26confirm%3Dt&splash=none).
