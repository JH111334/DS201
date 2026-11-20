# Kế hoạch đánh giá DS201

Theo [quyết định 19/11](DECISIONS.md), dùng ảnh, query, đáp án tham chiếu và split gốc của VietCultureVQA. Wiki từ release `wiki-cultural-20261117` là nguồn evidence ở inference. Metrics chưa chạy.

Số đếm từ các file split tại `cc8be795` là 94.884 câu train, 20.343 câu validation và 20.418 câu test. Khi chạy pilot, lưu danh sách query ID đã chọn và báo số câu thực chạy. Khóa query ID theo đường dẫn ảnh và `question_id` trong ảnh.

## Retrieval trong DS201

Checkout VietCultureVQA `cc8be795` cung cấp ba split và question–image–answer. Chưa tìm thấy qrels query–document hoặc query–image trong revision đã kiểm. Để trạng thái retrieval Recall@K, MRR và nDCG là `NOT_AVAILABLE` cho đến khi có qrels phù hợp. Dùng top-K, nguồn, độ phủ graph và ví dụ định tính để phân tích retrieval giai đoạn đầu.

Có thể review citation và các ca dễ nhầm trên mẫu nhỏ để tìm lỗi. Phần review phục vụ phân tích lỗi, không phải đầu vào bắt buộc cho phép chấm VQA.

## VQA

### Chạy pilot 60 câu

Gói `TEAM_PILOT_60.zip` gồm thư mục `inference/` với ảnh và câu hỏi A2, danh sách ứng viên BM25, nguồn ghi công và runner. Giải nén vào một thư mục riêng. Các lệnh dưới đây chạy từ thư mục vừa giải nén. Tham số `--model` trỏ đến snapshot Qwen2.5-VL-3B-Instruct revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. Pilot dùng Transformers 4.51.3, Accelerate 1.6.0, PyTorch và Pillow. Chọn `--device cuda` trên máy có CUDA và đủ bộ nhớ cho trọng số FP16 cùng ngữ cảnh.

```console
python pilot_qwen.py --model MODEL_DIR --inference inference --out run-closed --device cuda
python pilot_qwen.py --model MODEL_DIR --inference inference --candidates candidates-bm25.jsonl --out run-wiki40 --device cuda
```

Để thử nhanh, thêm `--limit 2`. Chạy lại cùng lệnh và bỏ giới hạn để tiếp tục các ID còn lại. Giữ cả thư mục output gồm cấu hình và các dòng đã xong trong `rows/`. Script xuất `predictions.jsonl` sau khi đủ 60 câu. Người chạy trả predictions và config của từng run cho evaluator. Danh sách `input_unit_ids` ghi đoạn đã cấp vào prompt. Muốn xác nhận câu trả lời dùng đúng nguồn cần xem nội dung đoạn.

Lượt Wiki40 dùng BM25 trên 5.629 text unit trong 40 bài, chọn tối đa ba bài khác nhau. Mỗi bài cấp tối đa 400 ký tự của đoạn có điểm cao nhất. Để tạo lại ứng viên, chạy `python scripts/pilot_bm25.py --bundle BUNDLE --queries inference/queries.jsonl --out candidates-bm25.jsonl` từ repo. Có thể dùng cùng tệp ứng viên để gỡ lỗi graph. Cấu hình so sánh chính thức của hai môn vẫn cần index multimodal của JH và graph của Minh.

### Chấm và đối chiếu

Tại repo DS201, thay các đường dẫn bằng thư mục đã giải nén và file kết quả. Truyền các lượt chạy theo thứ tự đối chứng mong muốn.

```console
python scripts/score_vqa.py --inference INFERENCE_DIR --evaluator EVALUATOR_DIR --split validation --run closed=run-closed/predictions.jsonl --run wiki40=run-wiki40/predictions.jsonl --out scores-val
```

Protocol `vietculture-a2-v1` chuẩn hóa casefold, Unicode NFC, bỏ khoảng trắng đầu/cuối và dấu kết câu `.!?…` cuối chuỗi, rồi tách theo khoảng trắng. Giữ dấu tiếng Việt, dấu phẩy, ký hiệu phần trăm và số lần lặp token. EM yêu cầu hai dãy token giống nhau. F1 dùng số token chung theo đa tập, tính từng câu rồi lấy trung bình trên toàn split. Abstain nhận 0 cho cả hai điểm. Các metric và mức chênh lệch nằm trên thang 0–1. Latency dùng trung vị của những câu có `latency_ms`; cột `latency_n` ghi số câu đó. Kết quả nằm trong `summary.json` và `per_query.jsonl`. Có thể ghép tệp sau với `source_mapping.jsonl` trong gói evaluator để xem lại từng ca. Bộ chấm từ chối query ID trùng, thiếu, thừa và gói inference lệch checksum.

Chấm đáp án sinh với `questions[].answer` gốc. Khóa Unicode NFC, quy ước khoảng trắng và tokenization trước khi chạy Normalized EM và Token F1. Giữ dấu tiếng Việt. Báo EM như tỷ lệ khớp đáp án sau chuẩn hóa và ghi rõ evaluator do team dùng. Ghi tỷ lệ abstain và số câu hợp lệ. Các đáp án tự do có thể được review trên mẫu nhỏ vì cách diễn đạt đúng có thể khác đáp án gốc.

| Đối chứng | Giữ cố định | Thay đổi |
|---|---|---|
| Flat với kho nền → Flat bổ sung Wiki | Cùng ảnh/câu hỏi/đáp án, retriever, generator và ngân sách evidence | Bổ sung nguồn Wiki vào kho nền để đo ảnh hưởng của corpus mở rộng |
| Flat Wiki → Graph Wiki | Cùng corpus Wiki, query, candidate docs, generator và ngân sách evidence | Bổ sung truy xuất graph để đo đóng góp của graph |

Nếu kho nền chưa chạy được, ghi cấu hình không retrieval thành closed-book. Kết quả khi thêm Wiki khi ấy đo lợi ích của việc cấp bằng chứng qua retrieval. Giữ policy ảnh và khai báo khả năng truy xuất giống nhau trong từng cặp so sánh.

`review.jsonl` dành riêng cho evaluator. Tệp giữ tối đa 12 ca thay đổi EM hoặc cùng trả lời sai, kèm ảnh, câu hỏi, đáp án gốc, dự đoán và ID bằng chứng đầu vào nếu runner cung cấp. Kiểm lại ý nghĩa tiếng Việt và đoạn nguồn trước khi kết luận lỗi của hệ thống.

## Split và resources

Giữ split tác giả. Dùng validation chọn cấu hình và test để báo cuối. Audit ảnh trùng byte hoặc gần trùng xuyên split và báo giới hạn. Nếu chạy một lát cắt vì giới hạn GPU, chốt query IDs trước và dùng cùng lát cắt cho mọi cấu hình. Gold và annotation sinh từ QA nằm ngoài index, graph và prompt. Wiki bổ sung chỉ dùng làm evidence ở inference. Nếu có supervised loss, dùng nhãn từ VietCultureVQA train. Giai đoạn này ưu tiên inference với pretrained model. Ghi hash dữ liệu, code và evaluator cùng latency và peak RAM/VRAM.
