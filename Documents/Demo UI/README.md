# DS201 · Hỏi đáp ảnh văn hóa Việt Nam

**DS201** · Theo dõi cách chọn đoạn cho câu hỏi, đối chiếu thực thể, quan hệ và câu nguồn trước bước sinh đáp án.

[Chế độ thường](https://drive.google.com/file/d/1AXP6Z8IcpZyZkwml210DQAn3AeA3F_0x/view) · [Mở rộng](https://drive.google.com/file/d/1MFuwlOUhYIO4wqCL17mgljqMwXx7lG2i/view) · [Demo UI trên Drive](https://drive.google.com/drive/folders/1wQzNmvwlMkxR6k580K8b8mKobL9b2CBn)

## Chạy tại máy

1. Tải [gói chạy](https://drive.google.com/file/d/1OnDV-QxK6dqCnpKid4FdQuYn7TGNCOwA/view) và kiểm tra SHA-256 theo [bảng mã băm trên Git](SHA256SUMS.txt). Các tên tệp trong bảng chỉ các bản trên Drive.
2. Giải nén, mở thư mục chứa `requirements.txt` và dùng Python 3.12 trong môi trường riêng.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app/demo_presentation.py --server.address=127.0.0.1 --server.headless=true --browser.gatherUsageStats=false --theme.base=light --theme.primaryColor="#174e42"
```

3. Mở [giao diện](http://127.0.0.1:8501). Chọn Vịnh Hạ Long và đọc đoạn tư liệu. Bật **Mở rộng** để xem quan hệ giữa hình ảnh hòn Đỉnh Hương và tờ tiền 200.000 đồng. Chọn Hát xoan hoặc Tết Trung thu để đối chiếu. Khi sửa câu hỏi, nhấn Tab để cập nhật.
4. Bấm tên bài dưới ảnh để xem chú thích. Truy xuất chạy tại máy. Mở liên kết nguồn cần Internet.

## Phạm vi trình chiếu

Ảnh khớp mã băm trong chỉ mục dùng vector SigLIP có sẵn. Ảnh mới dùng biểu đồ màu HSV. Hệ thống loại ảnh trùng byte và xếp hạng theo cosine. Câu hỏi giúp chọn tư liệu trong các bài liên quan. Mở rộng giữ ba ảnh, tìm thực thể và đi qua cạnh có trích dẫn khớp bài, phiên bản và mục. Khi thiếu cạnh, hệ thống giữ đoạn thường nếu có.

Bản này dừng ở tư liệu trước QA. Năm mẫu minh họa đã được chọn để trình chiếu. Chưa đánh giá độ chính xác trên câu hỏi tự do.

## Bàn giao

- [Mã nguồn giao diện và công cụ chuẩn bị](https://drive.google.com/file/d/1V8hWSFZaep5bEshBzelLH_Wk-f7OYvUO/view) dùng cùng phiên bản với gói chạy. Gói chạy đã có chỉ mục và dữ liệu.
- [Notebook Kaggle](https://drive.google.com/file/d/1aMyqp2rYifD-_hTBDrXVKbcl9dnDeYFu/view) kiểm tra mã băm của gói riêng tư và mở máy chủ trong phiên CPU. Địa chỉ loopback thuộc phiên Kaggle. Chưa xác minh đường truy cập ngoài phiên.
- [Hướng dẫn trong thư mục Drive](https://drive.google.com/file/d/1wJcrixQ31-1Vtp1TXWkJlMSXVAf_kWkE/view) đi kèm hai ảnh chụp ở độ phân giải 1366 × 768.
