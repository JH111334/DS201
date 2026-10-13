# Dữ liệu và quyền sử dụng

Tiền đề: [TOPIC](TOPIC.md); data phục vụ câu hỏi graph/QM và evaluator cụ thể. Mọi dataset thật đang HOLD; không download qua scaffold.

| Bộ | Vai trò dự kiến | Gate chưa đủ |
|---|---|---|
| fixtures/pilot.json | Contract replay synthetic MIT; không benchmark | Đã tự viết; image/region chỉ là ID/tọa độ fixture |
| E-VQA train | Query–evidence train cho QM | Official URL/terms/revision/checksum/reviewer và train-only fitting |
| E-VQA test | Kiểm định retrieval/VQA chính | Frozen entity/source grouping, gold/evaluator, duplicate audit |
| InfoSeek validation Unseen-Q/Unseen-E | Chuyển giao | Không tuning trên cùng validation rồi gọi held-out; rights/KB role/evaluator |
| Pilot tư liệu Việt Nam | Adaptation di sản/giáo dục | Nguồn có quyền, consent khi cần, qrels, alias/thiếu ảnh slice, thẩm định người dùng |

Trước dùng: official URL, accessed date, license/terms, immutable revision và SHA-256, reviewer, data role, split, qrels/gold/evaluator hash. Chia theo entity/source/group phù hợp, audit near-duplicate; không random split khi có leakage. Tokenizer/scaler/vocabulary và preprocessing học từ train; validation/test dùng artifact bất biến. Raw data/ảnh/models ở ngoài Git; registry chỉ giữ metadata được phép chia sẻ.
