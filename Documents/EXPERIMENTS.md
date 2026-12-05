# Kế hoạch đánh giá DS201

Theo [quyết định 19/11](DECISIONS.md), dùng ảnh, query, đáp án tham chiếu và split gốc của VietCultureVQA. Wiki từ release `wiki-cultural-20261117` là nguồn evidence ở inference. Metrics chưa chạy.

Số đếm từ các file split tại `cc8be795` là 94.884 câu train, 20.343 câu validation và 20.418 câu test. Khi chạy pilot, lưu danh sách query ID đã chọn và báo số câu thực chạy. Khóa query ID theo đường dẫn ảnh và `question_id` trong ảnh.

## Retrieval trong DS201

Checkout VietCultureVQA `cc8be795` cung cấp ba split và question–image–answer. Chưa tìm thấy qrels query–document hoặc query–image trong revision đã kiểm. Để trạng thái retrieval Recall@K, MRR và nDCG là `NOT_AVAILABLE` cho đến khi có qrels phù hợp. Dùng top-K, nguồn, độ phủ graph và ví dụ định tính để phân tích retrieval giai đoạn đầu.

Có thể review citation và các ca dễ nhầm trên mẫu nhỏ để tìm lỗi. Phần review phục vụ phân tích lỗi, không phải đầu vào bắt buộc cho phép chấm VQA.

## VQA

Chấm đáp án sinh với `questions[].answer` gốc. Khóa Unicode NFC, quy ước khoảng trắng và tokenization trước khi chạy Normalized EM và Token F1. Giữ dấu tiếng Việt. Báo EM như tỷ lệ khớp đáp án sau chuẩn hóa và ghi rõ evaluator do team dùng. Ghi tỷ lệ abstain và số câu hợp lệ. Các đáp án tự do có thể được review trên mẫu nhỏ vì cách diễn đạt đúng có thể khác đáp án gốc.

| Đối chứng | Giữ cố định | Thay đổi |
|---|---|---|
| Flat với kho nền → Flat bổ sung Wiki | Cùng ảnh/câu hỏi/đáp án, retriever, generator và ngân sách evidence | Bổ sung nguồn Wiki vào kho nền để đo ảnh hưởng của corpus mở rộng |
| Flat Wiki → Graph Wiki | Cùng corpus Wiki, query, candidate docs, generator và ngân sách evidence | Bổ sung truy xuất graph để đo đóng góp của graph |

Nếu kho nền chưa chạy được, ghi cấu hình không retrieval thành closed-book. Kết quả khi thêm Wiki khi ấy đo lợi ích của việc cấp bằng chứng qua retrieval. Giữ policy ảnh và khai báo khả năng truy xuất giống nhau trong từng cặp so sánh.

## Split và resources

Giữ split tác giả. Dùng validation chọn cấu hình và test để báo cuối. Audit ảnh trùng byte hoặc gần trùng xuyên split và báo giới hạn. Nếu chạy một lát cắt vì giới hạn GPU, chốt query IDs trước và dùng cùng lát cắt cho mọi cấu hình. Gold và annotation sinh từ QA nằm ngoài index, graph và prompt. Wiki bổ sung chỉ dùng làm evidence ở inference. Nếu có supervised loss, dùng nhãn từ VietCultureVQA train. Giai đoạn này ưu tiên inference với pretrained model. Ghi hash dữ liệu, code và evaluator cùng latency và peak RAM/VRAM.
