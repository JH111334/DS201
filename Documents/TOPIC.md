# Truy xuất ảnh văn hóa Việt Nam

Đây là đề tài chung của CS406 và DS201, theo [quyết định hiện hành](DECISIONS.md). Dữ liệu chọn là [Viet Cultural VQA](../data/DATA-CARD.md).

Người dùng nhập truy vấn tiếng Việt về một chủ thể văn hóa; hệ thống trả về ảnh liên quan, thứ hạng và nguồn. Phần trả lời ngắn dựa trên ảnh/tư liệu là đầu ra bổ sung, đánh giá riêng.

Lộ trình:
1. RAG cơ bản: lập chỉ mục ảnh và ngữ cảnh có nguồn, truy xuất ảnh phù hợp rồi tổng hợp câu trả lời từ bằng chứng.
2. mKG-RAG: bổ sung đồ thị tri thức đa phương thức để khai thác quan hệ giữa thực thể văn hóa, ảnh và tư liệu.

[mKG-RAG v2](https://arxiv.org/abs/2508.05318v2) và [upstream đã pin](../THIRD_PARTY_NOTICES.md) là nguồn phương pháp development. Bài báo giải quyết VQA; áp dụng cho truy xuất ảnh là phần nhóm điều chỉnh, chưa phải tái lập toàn bộ kết quả bài báo.

CS406 tập trung biểu diễn và quan hệ thị giác; DS201 tập trung học biểu diễn và cải thiện truy xuất. Hai môn dùng chung dữ liệu và [phép đánh giá](EXPERIMENTS.md). Repo hiện chưa triển khai baseline hay development.
