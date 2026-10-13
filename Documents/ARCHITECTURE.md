# Luồng xử lý dự kiến

Theo [đề tài](TOPIC.md) và [vai trò dữ liệu](DATA.md), hai repo dùng cùng luồng:

| Bước | Baseline RAG | Development mKG-RAG |
|---|---|---|
| Chuẩn bị | Kiểm quyền, ghép ảnh–ngữ cảnh, chia tập | Dùng cùng dữ liệu và split |
| Lập chỉ mục | Biểu diễn ảnh và ngữ cảnh | Thêm thực thể, quan hệ và đồ thị đa phương thức |
| Truy xuất | Xếp hạng ảnh theo truy vấn | Tìm và mở rộng bằng chứng trên đồ thị |
| Đầu ra | Ảnh, thứ hạng, nguồn; trả lời bổ sung nếu có | Giữ cùng đầu ra để so sánh |
| Đánh giá | Qrels truy xuất được review | Dùng cùng qrels và ngân sách bằng chứng |

Chọn encoder, graph extraction và generator sau khi kiểm license, dữ liệu và tài nguyên. Các bước này mới là thiết kế; repo hiện chỉ có Documents và data. Xem [thí nghiệm](EXPERIMENTS.md) trước khi triển khai.
