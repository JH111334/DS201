# DS201 · Trạng thái các luồng

Phạm vi nghiệm thu đầu tiên là Wiki40. Luồng gồm ingest canonical, embedding và indexing offline, B2 truy xuất online, Flat/Graph RAG và chấm VQA. DS201 kế thừa cách tách shortlist, evidence và generator từ DS335/SemEval v2.2. [Tiến độ thống nhất](PROGRESS.md) · [Kế hoạch chạy](CHOT-PIPELINE-VA-KE-HOACH-CHAY.md) · [Đặc tả module](Foundation/Module/PIPELINE-SPECIFICATION.md)

| Luồng | Đầu vào → đầu ra | Đã xác minh | Điều kiện nghiệm thu tiếp |
|---|---|---|---|
| A1 · Ingest | Bài và ảnh Wiki → document/revision, section, chunk, asset và occurrence | SHA-256 và decode RGB của 475 ảnh Wiki40. Kiểm đủ 496 occurrence và ba ảnh query validation ngoài gallery theo SHA. | Bản clean dùng manifest riêng và có diff theo ID. Full cần canonical cùng revision và quyết định quyền ảnh. |
| A2 · Dữ liệu đánh giá | Viet Cultural VQA → queries, splits và answer refs riêng | Khớp 60/60 ca với validation gốc. Scorer qua oracle và abstain trên 20.343 nhãn validation. | Ghim phiên bản split/gold/scorer cho lượt so sánh. Khóa chính sách chống leakage trước khi fit hoặc benchmark full. |
| Offline · Chunk và graph | Section, chunk và ảnh → graph cùng quote, span và provenance | Graph pilot đã dùng trong replay. 89 cạnh khớp nguồn canonical theo rules đang dùng. | Minh bàn giao export clean, receipt kiểm nghĩa cạnh, aliases, loader và ánh xạ canonical. Chỉ dùng cạnh đủ điều kiện theo bài/revision. |
| Offline · Embedding và index | Cache SigLIP/BGE-M3 và catalog → ma trận, IDs, projection và manifest | Wiki40 `cache_replay_only`. Full `staging_only`. Dựng lại khớp hash của manifest và payload cả hai phạm vi. | Ghim lineage encoder phục vụ query mới. Phạm vi full cần khóa gallery, quyền ảnh và cách xử lý 115 asset thiếu vector. |
| Online Stage 1 · B2 | Ảnh và câu hỏi tiếng Việt → shortlist và `candidates.jsonl` | Kiểm schema, nối occurrence về section và xếp hạng trên vector cache với bốn mức K. | Encode ảnh validation ngoài gallery, kiểm vector theo đúng checkpoint/processor và log ranking đã lọc self-match. |
| Online Stage 2 · Flat/Graph | Cùng shortlist B2 → evidence v2 → VLM và dự đoán | Hai ca replay có một lần đổi đoạn theo graph và một lần fallback về Flat. Gói evidence lặp lại khớp byte với bộ đếm token fixture. Loader runner nhận đủ 2/2 gói mỗi nhánh và giữ cùng thứ tự candidate. | Huỳnh Khang ghim runner và renderer/tokenizer, chạy cả hai nhánh trên cùng query, kiểm token thực, nguồn và prediction. |
| Đánh giá và host | Dự đoán và evidence IDs → điểm VQA, lỗi theo ca và số đo vận hành | Có B0 Closed và B1 BM25 đã chấm lại trên pilot. Đã chốt dùng VQA cho đối chứng chính. | Host sau khi hai tầng online qua nghiệm thu. Chạy B2 Flat trước, B3 Graph sau, rồi thay từng encoder. |

## Runner Stage 2 đã kiểm đến đâu

Loader của `run_vqa.py` v2 đã đọc hai gói replay và kiểm danh sách ứng viên theo thứ tự. Mã runner ghim SHA-256 `e712055e99370887a1d2167ea2af49f7e28868ed0cad9b25173118c9a4b8d1f3`. Entry point hiện yêu cầu evidence đủ ID của split đã chọn. Canary một query cần chế độ giới hạn query của runner hoặc harness gọi đúng renderer và backend đã ghim. Còn chờ log token thực, evidence sau render, câu trả lời và trạng thái lỗi cho cả Flat và Graph.

## Cấu hình đối chứng

- **B2** xếp hạng theo ảnh, loại ảnh query trùng SHA-256 trước khi cắt K và giữ mọi occurrence của ảnh được chọn. Mặc định top 10 ảnh và tối đa 3 cặp bài/revision. Sweep K ảnh `5, 10, 15, 20` trên validation. BGE-M3 chọn đoạn trong section đã truy được khi câu hỏi có tín hiệu phù hợp.
- **B3** dùng cùng shortlist. Graph mở một hop trong cùng bài/revision, tối đa 12 mệnh đề và fallback về Flat khi thiếu bằng chứng đủ điều kiện. Hai nhánh giữ tối đa 4 đoạn và 1.024 token evidence. Xác nhận lại ngân sách bằng renderer thật ở Stage 2.
- **VQA** giữ cùng query, split, generator, prompt, decode, budget và scorer khi so sánh Flat–Graph. Chấm Normalized EM và Token F1 theo cặp query. Mỗi lượt thử encoder tạo lại vector gallery và query theo cùng cấu hình. Test dùng cấu hình đã khóa từ validation.

[Nguồn A1/A2](VERIFICATION-20261121.md) · [Preflight Wiki40](B2-WIKI40-RECEIPT.json) · [Biên nhận Flat–Graph](B2-VQA-REPLAY-RECEIPT.json) · [Embedding/index](B2-EMBEDDING-INDEX-STATUS.md)
