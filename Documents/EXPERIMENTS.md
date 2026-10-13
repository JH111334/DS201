# Kế hoạch đánh giá

Theo [đề tài](TOPIC.md) và [dữ liệu](DATA.md), nhóm chạy baseline RAG trước rồi mới so với mKG-RAG. Hiện chưa có benchmark.

- Khóa gallery, query, qrels, split và cách chấm trước khi chạy.
- Đo Recall@K và MRR; dùng nDCG@K nếu qrels có mức độ liên quan. Chọn K trước comparison.
- Giữ cùng dữ liệu, encoder nền và ngân sách bằng chứng khi thêm đồ thị; thay từng thành phần để biết gain đến từ đâu.
- Xem riêng truy vấn về chủ thể văn hóa dễ nhầm, thiếu ngữ cảnh và ảnh gần trùng. Chỉ báo slice có đủ mẫu.
- Ghi cấu hình, data/code version, seed, invalid rate, thời gian và peak RAM/VRAM; báo cả trường hợp được cải thiện và bị giảm.

Nếu có trả lời bổ sung, đánh giá tính đúng và nguồn riêng với retrieval. Câu trả lời VQA chỉ được dùng làm gold sau review, không thay qrels ảnh.

Giả thuyết cần kiểm: đồ thị đa phương thức cải thiện truy xuất trên split chưa thấy so với RAG cơ bản. Gain do trùng ảnh, đổi gallery hoặc tăng ngân sách không đủ để kết luận. Chạy CPU trước; đo tài nguyên trước candidate GPU.
