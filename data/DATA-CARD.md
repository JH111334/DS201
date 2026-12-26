# Viet Cultural VQA — Data card

Dữ liệu cho [hỏi đáp ảnh văn hóa Việt Nam](../README.md#topic). Nhãn hỏi đáp dùng để chấm câu trả lời. Việc đánh giá tìm ảnh yêu cầu nhãn liên quan riêng.

| Trường | Nội dung |
|---|---|
| Nguồn | [Dangindev/viet-cultural-vqa](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa) |
| Ngày đối chiếu nguồn / kiểm byte | 13/10/2026 / 14/10/2026 |
| Revision | [cc8be7959e · mã đầy đủ trong hồ sơ nguồn](SOURCE-MANIFEST.json) |
| License | [Apache-2.0](LICENSE-APACHE-2.0.txt) do tác giả khai báo; [attribution](SOURCE-NOTICE.md). Chưa kiểm độc lập quyền từng ảnh |
| Kiểm kê Hub | 28.523 file; 28.505 ảnh; 12.920.176.643 byte |
| Payload mirror | 28.520 file; 28.505 ảnh; 12.920.147.074 byte; bỏ loader Python, README và .gitattributes |
| Đóng gói | [25 ZIP shard](BUNDLES.json) dưới 512 MiB/gói; tổng 12.924.980.008 byte |
| Integrity | Local checksum khớp nguồn; toàn bộ byte remote của DS201 khớp SHA-256/size, 0 mismatch |
| Trùng ảnh chính xác | 27.461 SHA-256 khác nhau; 1.044 file ảnh trùng byte |
| Near-duplicate thị giác | NOT_RUN |
| Review | Codex kiểm nguồn và byte; người review nhãn chưa phân công |
| Vai trò | Ảnh, câu hỏi tiếng Việt, đáp án tham chiếu và tư liệu văn hóa |
| Nhãn và tập đánh giá tìm ảnh toàn kho | HOLD — cần review query–gallery và chia nhóm ảnh/thực thể/nguồn |
| Mirror | UPLOAD_VERIFIED — [biên nhận kiểm tra](MIRROR-RECEIPT.json) |
| Dọn payload local | BLOCKED tại mốc bàn giao. Chưa có xác nhận xóa bản tạm trong biên nhận này. |

Dataset card và bảng split có số ảnh không khớp; dùng [manifest](SOURCE-MANIFEST.json) và [kiểm kê Hub](SOURCE-FILES.json.gz) tại revision đã pin. Số đếm và kiểm checksum không phải kết quả truy xuất.

ZIP giữ nguyên đường dẫn và byte ảnh, JSON. [Mã băm từng tệp](VERIFIED-FILES.json.gz) hỗ trợ đối chiếu khi giải nén. Giấy phép MIT của kho mã không áp dụng cho dữ liệu.

## Đánh giá hỏi đáp

[Tập kiểm thử](../results/config/full_test.json) có 20.418 câu và 4.263 nhóm ảnh. [Bảng A2](../results/vqa/models.csv) giữ nguyên tập kiểm thử để so sánh chín cấu hình. [Thống kê ảnh trùng](../Documents/DATA.md) tách 1.026 câu liên quan đến ảnh trùng byte với tập huấn luyện. Không đưa đáp án kiểm định hay kiểm thử vào chỉ mục hoặc đồ thị. Việc thay đổi nhãn chuẩn, tên gọi thay thế hoặc bộ chấm cần thẩm định riêng.
