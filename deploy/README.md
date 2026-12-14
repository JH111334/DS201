# Triển khai Nét Việt và sử dụng adapter

## Demo Nét Việt

[Mã nguồn Nét Việt](NetViet/) đi kèm [hướng dẫn triển khai Modal](NetViet/README.md). Tải [NetViet-Inputs.zip](https://drive.google.com/file/d/1ArPDbOX5cNy3IGLuO4eMtU98DxSXS-9A/view) vào thư mục này và giữ nguyên tệp ZIP. Gói chứa chỉ mục, đồ thị, bộ truy xuất Q3, adapter G1 và adapter RAG-aware.

Từ gốc repo, chạy kiểm tra trên CPU trong môi trường Python 3.12 riêng.

~~~sh
python -m pip install -r deploy/NetViet/requirements.txt
python -B deploy/NetViet/release.py check
~~~

Lệnh trên xác minh SHA-256 và chạy kiểm thử cục bộ. Lệnh triển khai trong hướng dẫn Modal sẽ tạo dịch vụ công khai và phát sinh chi phí. Dùng thông tin đăng nhập riêng của người triển khai, lưu bên ngoài repo.

## Bốn cấu hình dẫn đầu theo BERTScore E5

Các tệp trong [best](best/) là trọng số LoRA của CulturalPangea-7B, mỗi tệp có 224 tensor. Cần mô hình nền và phương pháp chọn bằng chứng tương ứng để tái lập kết quả.

| Cấu hình | E5 F1 × 100 | Cách dùng |
|---|---:|---|
| [G1](best/G1.pt) | 88,145 | Closed, đầu vào gồm ảnh và câu hỏi |
| [V6-RAFT](best/V6-RAFT.pt) | 88,136 | Adapter RAFT riêng, truy xuất Q3 và Jina theo tỷ lệ 55/45 |
| [B2](best/B2.pt) | 87,158 | Jina và BM25, xếp lại bằng thực thể |
| [B1](best/B1.pt) | 87,139 | Jina và BM25 |

B1 và B2 dùng cùng trọng số, nên hai tệp có cùng SHA-256. Khi đối chiếu hai cấu hình trên Nét Việt, tắt công tắc RRF (Jina + Q3) và chọn RAG hoặc RAG + Entity. Bật công tắc chỉ thay bộ truy xuất. Nét Việt gốc dùng cùng adapter RAG-aware cho cả ba chế độ có tư liệu, gồm cả B3. Để dùng V6-RAFT, cần nạp adapter riêng vào dịch vụ hỗ trợ PEFT.

## Khôi phục adapter cho PEFT

Trong môi trường CPU riêng với PyTorch và safetensors, chạy từ gốc repo. Thay tên cấu hình bằng G1, B1, B2 hoặc V6-RAFT.

~~~sh
python -m pip install torch safetensors
python deploy/restore_adapter.py V6-RAFT
~~~

Lệnh kiểm [mã băm](best/manifest.json), đọc trọng số ở chế độ weights_only và tạo thư mục mới trong `deploy/peft/` với `adapter_config.json` và `adapter_model.safetensors`. Mỗi thư mục đầu ra chỉ được tạo một lần. Dùng mô hình nền `neulab/CulturalPangea-7B` tại revision `5df045f3d042a66ee07b340ea1ce8b50e96fa58f`. Kiểm tra [điều kiện sử dụng mô hình](https://huggingface.co/neulab/CulturalPangea-7B) trước khi triển khai.
