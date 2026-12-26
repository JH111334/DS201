# DS201 · Cấu hình thực nghiệm

| Phép đối chiếu | Hồ sơ | Trường cần đọc |
|---|---|---|
| Truy xuất Vi-WIT | [retrieval.json](retrieval.json) | Quy mô tập, seed, kích thước lô và bootstrap |
| Kho tri thức | [wiki.json](wiki.json) và [stage2.json](stage2.json) | Đơn vị tìm kiếm, ngưỡng và hệ số gộp hạng |
| Đầu vào bộ sinh | [generation.json](generation.json) | Xử lý ảnh, hàm mất mát và điều kiện từng nhánh |
| Huấn luyện | [train.json](train.json) và [adapter_config.json](adapter_config.json) | Số mẫu, bước cập nhật, hạng LoRA và lớp đích |
| Kiểm thử | [full_test.json](full_test.json) | Phiên bản, tập câu hỏi, số ảnh và nhóm |
| Chấm ngữ nghĩa | [semantic.json](semantic.json) | Mô hình chấm, phiên bản và nguồn |

Các tệp lưu tham số của từng phép đo. Việc tính lại thống kê từ [notebook](../../notebooks/README.md) chỉ cần bảng kết quả. Huấn luyện và suy luận cần thêm dữ liệu cùng trọng số tương ứng.
