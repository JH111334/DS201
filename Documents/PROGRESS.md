# DS201 · Kết quả và phạm vi nghiệm thu

[Báo cáo PDF](../results/report.pdf) · [Nguồn LaTeX](../results/latex/main.tex) · [Bảng điểm](../results/README.md) · [Notebook](../notebooks/README.md)

## Kết quả trên tập kiểm thử

Trên 20.418 câu VietCultureVQA, G1 trả lời từ ảnh và câu hỏi đạt 47,73% Token F1. Thêm đoạn truy xuất khi suy luận làm điểm còn 41,45%. V6-RAFT học với tài liệu ngay từ đầu đạt 47,72%. Hai cấu hình gần bằng điểm vẫn có thể sai ở các câu khác nhau.

| Phạm vi | Đầu ra đã có | Đối chiếu |
|---|---|---|
| Truy xuất Vi-WIT | Tám hệ thống, 16 lượt kiểm thử đầy đủ. Jina-CLIP v2 đạt 20,80% Recall@10 trên 1.000 truy vấn. | [Theo hệ thống](../results/retrieval/summary.csv) |
| Tinh chỉnh không kèm tài liệu | Qwen tăng từ 11,07% lên 42,92% Token F1. CulturalPangea tăng từ 13,44% lên 47,73%. | [Chín cấu hình](../results/vqa/models.csv) |
| Học tiếp từ G1 | B1, B2 và B3 lần lượt đạt 44,26%, 44,29% và 43,99% Token F1. | [Dự đoán từng câu](../SourceCode/ragaware_final/results/201FINAL.csv) |
| Học với tài liệu từ đầu | Trong 906 câu mất khớp khi thêm tài liệu vào G1, V6-RAFT khôi phục 731 câu. Nhánh này cũng giữ 52 trong 203 lần sửa đúng. | [Các trường hợp đổi đáp án](../results/vqa/cases.json) |

## Điều kiện còn mở

Nhãn liên quan để đánh giá tìm ảnh toàn kho vẫn ở trạng thái **HOLD**. [Phân tích ảnh trùng](DATA.md) tách phần trùng byte, chưa loại mọi bản gần trùng. Việc mở lượt huấn luyện, suy luận mới hoặc sử dụng thêm dữ liệu cần quyền và tài nguyên riêng. Các biên nhận Wiki40 và Dev xác nhận từng mốc, không đại diện cho toàn bộ tập kiểm thử.

[Kiến trúc](ARCHITECTURE.md) · [Cách đọc các mốc](PIPELINE-STATUS.md) · [Giao thức đánh giá](EXPERIMENTS.md) · [Kế hoạch Wiki40 ban đầu](CHOT-PIPELINE-VA-KE-HOACH-CHAY.md)

## Tài liệu và bằng chứng

- [Trạng thái từng luồng](PIPELINE-STATUS.md) ghi đầu vào, đầu ra, cấu hình đã kiểm và điều kiện nghiệm thu.
- [Trạng thái embedding/index](B2-EMBEDDING-INDEX-STATUS.md) giữ số hàng, phạm vi sử dụng, lệnh tái lập và checksum.
- [Kiểm chứng A1/A2](VERIFICATION-20261121.md) · [Kiểm đường hệ thống R2](VERIFICATION-STATUS-20261121-R2.md) · [Biên nhận pilot nguồn](https://github.com/JH111334/DS201/blob/c08c8d24b78c5184f06a1de5272139dbf636c289/Documents/PILOT-RECEIPT-20261121.json) · [Biên nhận Flat–Graph](B2-VQA-REPLAY-RECEIPT.json).
- [Wiki1421 B64](Wiki1421-B64/RUNBOOK.md) dẫn tới mã, launcher, biên nhận năm nhánh và gói dựng G_v.
- [Wiki1421 A96](Wiki1421-A96/RUNBOOK.md) dẫn tới gói mã H1, Entity và Graph, nguồn runtime và biên nhận VQA.

[Data card và mirror](../data/DATA-CARD.md) · [Quy tắc làm việc chung](COLLABORATION.md) · [Tiến độ trước khi hợp nhất](https://github.com/JH111334/DS201/blob/c6fae6ca1e8a52a92131c45123d4d231495d5759/Documents/PROGRESS.md)

## Tài liệu trình bày

[Giao diện tại máy](../SourceCode/app.py) · [Thư mục trình bày trên Drive](https://drive.google.com/drive/folders/1bkDJyI12ETIUTr9RMRrKNvJBWIrU7vZv) · [Bản trình chiếu](https://www.canva.com/design/DAHdEg9c2UQ/edit)
