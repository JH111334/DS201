# 201FINAL · RAG-aware LoRA trên VietCultureVQA

[Báo cáo Word, PDF và gói đối chiếu trên Drive](https://drive.google.com/drive/folders/11vMwBXski6udeqO9i11A2mI0vn7BUxmn)

Ba nhánh trả lời cùng 20.418 câu Test thuộc 4.263 nhóm ảnh. Bảng dùng điểm A2 đã chấm lại và BLEU-4 toàn tập.

| Cấu hình | EM (%) | Token F1 (%) | BLEU-4 |
|---|---:|---:|---:|
| G1 Closed-book | 7,70 | 47,73 | 0,2269 |
| G1 + RAG | 4,26 | 41,45 | 0,1958 |
| B1 · Hybrid RAG | 5,62 | 44,26 | 0,2060 |
| B2 · RAG + Entity | 5,68 | 44,29 | 0,2052 |
| B3 · Graph + Entity | 5,55 | 43,99 | 0,2037 |

So với G1 + RAG, B1 tăng 2,81 điểm F1 và có thêm 278 câu đúng hoàn toàn. Mẫu lệnh cũng thay đổi nên mức tăng này phản ánh toàn bộ cấu hình. B2 cao hơn B1 0,03 điểm F1, khoảng tin cậy 95% từ −0,19 đến +0,26 điểm. B3 thấp hơn B2 0,30 điểm. B3 giải mã theo nhóm 32 câu trên Modal, hai nhánh Kaggle giải mã từng câu. Trong 324 câu có cùng văn bản bằng chứng, B2 và B3 trả lời trùng nguyên văn 322 câu.

## Đối chiếu từng bảng

- [Huấn luyện](configs/train.json) và [adapter](configs/adapter_config.json) ghi thông số của 2.017 mẫu, một epoch và 127 bước cập nhật. [Biên nhận](receipts/train.json) ghi số bước cập nhật và mã băm trọng số.
- [Full Test](configs/full_test.json) ghi phiên bản mô hình, P1, trọng số truy xuất, ngân sách bốn đoạn và các gói phần mềm. [Stage 2](configs/stage2.json) ghi tham số xếp hạng. H1 dùng BM25 và Jina-CLIP-v2 với RRF có trọng số. B2 dùng chung kết quả H1 với B1 và B3.
- [Kết quả](results/test.json) gồm thống kê ghép cặp, 10.000 mẫu bootstrap theo cụm ảnh với seed 42, các chủ đề và nhóm độ khó. Trong changed21, same chỉ các câu có văn bản bằng chứng giống nhau giữa B3 và B2.
- [Đối chiếu G1](results/201FINAL.metrics.json) gồm điểm gốc, thắng, hòa, thua và khoảng tin cậy. Mức tăng tương đối bằng 100 × (điểm mới / điểm G1 + RAG − 1), tính trước khi làm tròn. SacreBLEU 2.6.0 dùng một đáp án chuẩn mỗi câu, chuẩn hóa A2, tách theo khoảng trắng và không làm trơn. [VietMEAgent](https://arxiv.org/abs/2511.09058) thiếu thông tin để xác nhận cùng tập Test và cách chấm BLEU-4.

## Kiểm tra bằng CPU

Trong thư mục này, chạy `python -B verify.py` bằng Python 3.12 để kiểm SHA-256, số câu, mã adapter, cấu hình, chênh lệch và tổng số cặp. Lệnh in mức tăng tương đối của từng nhánh so với G1 + RAG.

Để tái chấm với dữ liệu được cấp quyền, dùng NumPy và sacrebleu==2.6.0 rồi chạy `python -B verify.py --inputs INPUT`. Thư mục INPUT cần answer_refs.jsonl của A2 và năm tệp dự đoán nguyên bản mang tên B1.jsonl, B2.jsonl, B3.jsonl, G1_lora_flat_rag.jsonl và G1_lora_closed.jsonl. Giữ nguyên nội dung khi đổi tên. Bộ kiểm tra đối chiếu mã băm và ghép theo query_id.

## Phạm vi mã nguồn

Các mô-đun trong runtime minh họa cấu hình đã dùng để huấn luyện LoRA, xếp hạng và đóng gói bằng chứng, sinh đáp án và chấm A2. Bộ giải mã B3 xử lý 20.416 câu theo nhóm 32 và hai câu cuối theo nhóm hai. Chưa xác nhận tính tương đương từng token với giải mã tuần tự.

Gói này hỗ trợ đối chiếu và tái chấm bằng CPU khi có dữ liệu được cấp quyền. Các mô-đun trích dẫn không tạo thành môi trường chạy GPU độc lập. Mã băm trong biên nhận định danh các tệp của lượt chạy gốc. SHA256SUMS.txt định danh các tệp trong gói này.
