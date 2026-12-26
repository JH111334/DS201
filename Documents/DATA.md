# Dữ liệu và đơn vị đánh giá

| Nguồn | Đơn vị | Phạm vi |
|---|---|---|
| [Vi-WIT-M2KR](../results/config/retrieval.json) | Cặp ảnh và câu hỏi, một đoạn tham chiếu | 10.000 truy vấn huấn luyện, 1.000 kiểm định và 1.000 kiểm thử. Kho ứng viên có 50.000 đoạn. |
| [Wiki40](B2-WIKI40.md) | 40 bài, 475 ảnh và 496 lần xuất hiện | Kiểm tra liên kết ảnh với vị trí trong bài, nạp chỉ mục và phát lại truy vấn. |
| [Wiki1421](../results/config/wiki.json) | 1.421 bài, 13.728 mục, 15.006 đoạn dựng đồ thị | 34.977 đơn vị trong chỉ mục tìm kiếm. Một đoạn dựng đồ thị có thể khác ranh giới đơn vị tìm kiếm. |
| [Viet Cultural VQA](../data/DATA-CARD.md) | 135.645 câu thuộc 12 chủ đề | 94.884 câu huấn luyện, 20.343 câu kiểm định và 20.418 câu kiểm thử. |

## Ảnh trùng và rò rỉ nhãn

Vi-WIT gom truy vấn theo bài hoặc mã băm ảnh trước khi chia tập. Tập kiểm thử gồm 829 nhóm. Thứ hạng trên Vi-WIT không đo trực tiếp khả năng chọn bằng chứng trong Wiki1421.

[Tập kiểm thử hỏi đáp](../results/config/full_test.json) có 4.284 tệp ảnh thuộc 4.263 nhóm theo mã băm. Trong đó 212 tệp trùng byte với tập huấn luyện, liên quan đến 1.026 câu. [Phân tích độ nhạy](../results/vqa/g1_vs_flat_unseen_breakdown.csv) tách riêng 19.392 câu còn lại. Khác mã băm vẫn có thể là hai bản nén hoặc cắt từ cùng ảnh.

Đáp án kiểm định và kiểm thử chỉ dùng khi chấm. Không đưa các đáp án này vào chỉ mục, đồ thị hay quá trình tinh chỉnh. Phép đo truy xuất ảnh toàn kho còn cần nhãn liên quan theo từng truy vấn và thẩm định ảnh gần trùng.
