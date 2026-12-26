# Giao thức và giới hạn so sánh

[Phạm vi từng mốc](PIPELINE-STATUS.md) · [Dữ liệu](DATA.md) · [Báo cáo PDF](../results/report.pdf) · [Nguồn LaTeX](../results/latex/main.tex)

## Thứ hạng đoạn tham chiếu

Trên 1.000 truy vấn Vi-WIT, Recall@K đếm tỷ lệ truy vấn có đoạn tham chiếu trong K vị trí đầu. MRR@10 lấy trung bình nghịch đảo hạng, với đóng góp bằng 0 nếu đoạn nằm ngoài mười vị trí đầu. [Bảng tổng hợp](../results/retrieval/summary.csv) dùng 16 lượt kiểm thử đầy đủ. Với các mô hình huấn luyện ba lần, [độ lệch giữa seed](../results/retrieval/seed_sd.csv) phản ánh biến thiên khi học lại. [Khoảng tin cậy ghép cặp](../results/retrieval/cross_paired_ci.csv) phản ánh biến thiên khi lấy mẫu lại theo 829 nhóm truy vấn.

## Chấm câu trả lời

Giao thức A2 chuẩn hóa Unicode NFC, kiểu chữ, khoảng trắng và dấu kết câu, giữ dấu tiếng Việt. EM yêu cầu khớp toàn bộ chuỗi token. Token F1 tính phần giao có xét số lần xuất hiện của từng token rồi lấy trung bình trên các câu. Câu từ chối nhận 0 ở cả hai chỉ số.

[Bảng chín cấu hình](../results/vqa/models.csv) báo EM và Token F1 theo phần trăm. Cột E5 là BERTScore F1 nhân 100 với multilingual-e5-small tầng 12. [Phép chấm bổ sung](../results/vqa/semantic.json) dùng mBERT tầng 9. Không ghép hai thang điểm vào cùng một thứ hạng.

## Đối chứng ghép cặp

[B1–B3](../SourceCode/ragaware_final/README.md) dùng chung trọng số sau 127 bước học tiếp. [Đối chiếu theo câu](../results/vqa/paired_counts.csv) ghi B2 sửa 194 câu B1 chưa khớp và làm mất 181 câu từng khớp. Chênh lệch Token F1 của B2 trừ B1 là +0,03 điểm phần trăm với [khoảng tin cậy 95%](../results/vqa/report_ci.csv) từ −0,19 đến +0,26. Chưa đủ bằng chứng để khẳng định lợi ích chung của tín hiệu thực thể.

B3 thấp hơn B2 khoảng 0,30 điểm phần trăm Token F1. [Cấu hình suy luận](../results/config/full_test.json) dùng lô 32 câu cho B3, còn B1 và B2 giải mã từng câu. Vì vậy, mức giảm chưa cô lập riêng tác động của đồ thị. V6-RAFT còn thay đổi cả khởi tạo, số mẫu học và nguồn tư liệu. So sánh V6-RAFT với B1–B3 chỉ có ý nghĩa ở cấp hệ thống.

[Notebook phát lại](../notebooks/05_a2_replay.ipynb) sử dụng dự đoán đã lưu. Việc tái lập điểm không xác nhận mô hình đã sử dụng đúng đoạn văn hoặc vùng ảnh.
