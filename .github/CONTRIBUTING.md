# Cách đóng góp

Đọc [đề tài](../README.md#topic) và [tiến độ](../Documents/PROGRESS.md) trước khi sửa.

1. Mở issue, nêu việc cần làm và đầu ra.
2. Tạo branch, sửa trong phạm vi issue, mở PR để một thành viên khác review.
3. Cập nhật Documents khi đổi phạm vi, dữ liệu hoặc tiến độ; dẫn nguồn và ghi rõ việc đã làm.

Kiểm tra từ thư mục gốc bằng Python 3.12 trước khi mở pull request.

```bash
python notebooks/review.py
python -m unittest discover -s notebooks -v
python -m unittest discover -s tests -v
```

Khi thay số liệu, đối chiếu [nguồn](../results/sources.json), ghi rõ tập đánh giá và cập nhật [SHA-256](../results/sha256.json) sau khi xác minh. Giữ dữ liệu thô, trọng số, thông tin xác thực và đường dẫn cá nhân ngoài repo. Xem [quy ước cộng tác](../Documents/COLLABORATION.md).

Đồng bộ quyết định dùng chung về dữ liệu và protocol; giữ pipeline, output và phép đánh giá theo phạm vi DS201. Kiểm liên kết, nội dung và license trước khi merge; không ghi kiểm tra tài liệu thành kết quả nghiên cứu.
