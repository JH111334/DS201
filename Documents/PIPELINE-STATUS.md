# DS201 · Phân biệt các mốc đánh giá

[Báo cáo PDF](../results/report.pdf) · [Nguồn LaTeX](../results/latex/main.tex) · [Kết quả chính](PROGRESS.md)

## Wiki40 và thử nghiệm ban đầu

[Kho thử nghiệm Wiki40](B2-WIKI40.md) có 40 bài, 1.133 mục, 5.629 đoạn chuẩn, 475 ảnh giải mã được và 496 lần xuất hiện. Nhóm kiểm tra khả năng nạp lại chỉ mục và truy xuất trên vector lưu sẵn tại K bằng 5, 10, 15 và 20. [Hai ca phát lại](B2-VQA-REPLAY-RECEIPT.json) kiểm tra một lần đổi đoạn và một lần giữ đoạn ban đầu. Đây là kiểm tra tích hợp.

Trong tài liệu Wiki40, B2 chỉ tuyến truy xuất và B3 chỉ nhánh mở rộng đồ thị. Thử nghiệm 60 câu kiểm định với Qwen từng dùng B1 cho BM25. Các ký hiệu đó chỉ có nghĩa trong đúng mốc tương ứng.

## Wiki1421 và hai mẫu kiểm định

[Wiki1421](../results/config/wiki.json) có 1.421 bài và 34.977 đơn vị tìm kiếm. Hai mẫu dưới đây dùng CulturalPangea G1 trước khi học tiếp.

| Mẫu | Mục tiêu | Kết quả kiểm định |
|---|---|---|
| [A96](Wiki1421-A96/RESULTS.md) | Thử ngân sách 0, 1, 2 và 4 đoạn với P0. So cách chọn đoạn với P1. | Một đoạn tốt nhất trong các mức có tư liệu. Với P1, Closed đạt 54,25%, Flat đạt 41,71% Token F1. |
| [B64](Wiki1421-B64/RESULTS.md) | Kiểm tra điều kiện thay đoạn bằng quan hệ phù hợp hơn. | Guard dùng đoạn đồ thị ở 7/64 câu. Token F1 đạt 44,08%, so với 38,47% của Graph và 47,59% của Closed. |

Hai mẫu khác thành phần. Không dùng hiệu giữa điểm A96 và B64 để ước lượng cải thiện trên tập kiểm thử. Xem [bảng Dev](../results/vqa/dev.csv) và [điều kiện tiếp nhận dữ liệu](Wiki1421-A96/RAG-AWARE-PREPARATION.md).

## Kiểm thử trên 20.418 câu

Trong [lượt cuối](../SourceCode/ragaware_final/README.md), B1 là truy xuất lai, B2 thêm thực thể, B3 thêm quan hệ. Cả ba dùng trọng số bước 127 sau khi tiếp tục học từ G1. V6-RAFT khởi tạo từ mô hình gốc, dùng bộ truy xuất và lịch học riêng. Không gán Guard của B64 cho B3 ở lượt kiểm thử.

[Chấm lại ba nhánh](../notebooks/05_a2_replay.ipynb) · [Điều kiện so sánh](EXPERIMENTS.md) · [Trạng thái chỉ mục lịch sử](B2-EMBEDDING-INDEX-STATUS.md)
