# DS201 · Hỏi đáp ảnh văn hóa Việt Nam

Giao diện hỏi đáp ảnh của DS201. Chạy độc lập với ứng dụng hiện có trong SourceCode/app.py.

Giải nén [gói dữ liệu và chỉ mục](https://drive.google.com/file/d/1OnDV-QxK6dqCnpKid4FdQuYn7TGNCOwA/view) ngoài kho mã. SHA-256 của gói là `4aa691884e9c90f441187e32adfb7155a6a294d950977fbf222b65e8a9488f2f`.

Từ thư mục chứa SourceCode, dùng Python 3.12 trong môi trường riêng. Biến VCQA_DATA_ROOT trỏ đến thư mục chứa artifacts sau khi giải nén. Nếu bỏ qua biến này, ứng dụng tìm artifacts cùng cấp với SourceCode.

```powershell
$env:VCQA_DATA_ROOT = (Resolve-Path ../VCVQA-demo).Path
python -m pip install -r SourceCode/demo_ui/requirements.txt
python -m streamlit run SourceCode/demo_ui/app.py --server.address=127.0.0.1 --theme.base=light --theme.primaryColor="#174e42"
```

Chọn ảnh, sửa câu hỏi và nhấn Tab. Mở rộng tìm cạnh và câu trích dẫn liên quan. Cả hai chế độ chỉ hiển thị tư liệu trước QA. Ảnh mới chưa có vector SigLIP dùng biểu đồ màu HSV.
