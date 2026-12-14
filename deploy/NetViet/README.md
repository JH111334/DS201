# Nét Việt trên Modal

Khi dùng mã trong repo, đặt [NetViet-Inputs.zip](https://drive.google.com/file/d/1ArPDbOX5cNy3IGLuO4eMtU98DxSXS-9A/view) trong thư mục `deploy/`. Dùng Python 3.12 và ổ đĩa còn ít nhất 8 GB. Dữ liệu được kiểm tra và giải nén bằng chương trình. Không cần GPU trên máy cá nhân.

## Xác minh bản phát hành

Chạy từ thư mục `deploy/`. Đối chiếu mã SHA-256 của gói đầu vào với [inputs.json](inputs.json). Lệnh `check` bên dưới kiểm tra cả gói ZIP, từng tệp sau khi giải nén và mã nguồn theo [files.sha256](files.sha256).

## Dựng và chạy

Các lệnh sau dùng PowerShell trên Windows. Dùng môi trường mới để tránh ghép nhầm thư viện. Đăng nhập bằng tài khoản Modal của người triển khai. Kiểm tra workspace và ngân sách trên Modal trước khi dựng. Chọn workspace riêng chưa có ứng dụng cùng tên `ds201netviet`.

```powershell
Set-Location NetViet
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B release.py check
.\.venv\Scripts\python.exe -m modal token new
.\.venv\Scripts\python.exe -m modal profile list
.\.venv\Scripts\python.exe -B release.py all
```

Trên Linux hoặc macOS, dùng `cd NetViet`, `python3.12 -m venv .venv` và thay đường dẫn Python bằng `.venv/bin/python`. Nếu đã đăng nhập đúng workspace thì bỏ qua lệnh tạo token.

- `check` kiểm mã băm, tài nguyên web và bộ kiểm thử trên CPU. Lệnh này không gửi dữ liệu lên Modal.
- `stage` dựng image trên CPU Modal, tải đúng revision từ Hugging Face và GitHub, xác minh đầu vào, dựng BM25 và đồ thị rồi ghi `serve.py` tại máy. Cần kết nối mạng khi dựng và quyền truy cập các mô hình theo giấy phép nguồn.
- `deploy` dùng image vừa tạo trong cùng workspace. Lệnh `all` thực hiện cả hai bước. Terminal in đường dẫn công khai có nhãn `ds201netviet`. Lần đầu dựng lâu hơn khởi động một phiên đã có image.
- Không chia sẻ cấu hình đăng nhập, thư mục môi trường hoặc tệp sinh ra khi dựng. Dùng cùng workspace khi chạy lại `deploy`. Nếu thay đổi mã, dựng lại từ bản đã kiểm tra.

## Bốn chế độ và truy xuất

| Chế độ | Tắt RRF ( Jina + Q3 ) | Bật RRF ( Jina + Q3 ) |
|---|---|---|
| Closed | G1 chỉ đọc ảnh và câu hỏi | G1 vẫn chỉ đọc ảnh và câu hỏi. Tư liệu hiển thị riêng |
| RAG | Jina và BM25 | Jina và Q3 |
| RAG + Entity | Jina và BM25, sau đó xếp lại theo thực thể | Jina và Q3, sau đó xếp lại theo thực thể |
| Graph + Entity | Jina và BM25, sau đó dùng đồ thị và thực thể | Jina và Q3, sau đó dùng đồ thị và thực thể |

Công tắc chọn cặp bộ truy xuất. Hai cặp đều hợp nhất thứ hạng bằng RRF. Khi bật, Q3 ViQM R8 PhoBERT dùng trọng số 0,55 và JinaCLIP v2 dùng 0,45. Mỗi nhánh đưa vào 50 ứng viên. Hệ thống dùng k = 60, giữ 20 kết quả, gom tối đa 10 bài và lấy tối đa bốn đoạn. Hai chế độ có thực thể tiếp tục dùng vector Jina của ảnh và câu hỏi.

Ba chế độ có tư liệu dùng CulturalPangea 7B với RAG-aware LoRA và prompt P1. Công tắc không đổi LoRA. Mô hình giải mã greedy FP16, tối đa 128 token. Dữ liệu mới được suy luận trực tiếp. Gói có trọng số LoRA, Q3, PhoBERT, vector, corpus, ánh xạ và đồ thị. Danh mục ở `model-build` xác định nguồn và mã băm của Pangea, CLIP, Jina và BLIP. Mã nguồn LLaVA-NeXT được ghim theo commit. Nguồn ảnh mẫu và giấy phép nằm trong `public/credits.json`. Chỉ dùng tài nguyên theo quyền được cấp.

## Vận hành và đối chiếu

Một GPU L40S phục vụ lần lượt từng câu hỏi, từ 3 đến 5 CPU và 12 đến 32 GiB RAM. Trang web dùng CPU riêng. GPU ngừng sau khoảng 45 giây nhàn rỗi và cần nạp lại khi có yêu cầu mới. Giai đoạn dựng image, thời gian chờ GPU, trạng thái bộ nhớ đệm, độ dài đáp án và mạng có thể làm thời gian khác nhau.

Dùng ảnh bánh xèo, hỏi “Món ăn trong ảnh có tên là gì?”. Kiểm tra từng chế độ khi bật và tắt công tắc. Chọn So sánh để xem lại các câu trả lời cùng ảnh và câu hỏi. Thư mục `verification` chứa kết quả kiểm tra chức năng trên web, không đại diện cho điểm Full Test. Có thể chạy lại chín lượt trên đường dẫn của mình bằng các lệnh sau. Các lượt này sử dụng GPU và phát sinh chi phí.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe test_web.py "URL_CUA_UNG_DUNG"
```

Ứng dụng cho phép truy cập công khai. Bộ đếm chung khởi tạo 1.450 giây, trừ cả dự phòng thời gian nghỉ và dừng nhận câu hỏi khi còn dưới 360 giây. Đây là giới hạn của ứng dụng. Chi phí CPU, RAM, dựng image và lưu lượng vẫn do Modal ghi nhận. Đặt giới hạn chi tiêu trên workspace nếu cần và dừng ứng dụng sau buổi demo.

```powershell
.\.venv\Scripts\python.exe -m modal app stop ds201netviet
```
