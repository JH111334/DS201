# DS201 · Từ truy xuất đến chấm điểm

Năm notebook chạy độc lập bằng Python 3.12. Mỗi bài đọc [kết quả đã lưu](../results/README.md) và kiểm tra một phần của thí nghiệm. Notebook 05 chấm lại dự đoán gốc trên CPU.

| Câu hỏi | Dữ liệu |
|---|---|
| [01 · Mở rộng danh sách có ích đến đâu?](01_viwit_retrieval.ipynb) | [retrieval/summary.csv](../results/retrieval/summary.csv) |
| [02 · Tín hiệu nào quyết định hạng đầu?](02_wiki1421_evidence.ipynb) | [config/full_test.json](../results/config/full_test.json) |
| [03 · Vì sao có bước 127?](03_lora_training.ipynb) | [config/train.json](../results/config/train.json) |
| [04 · Flat sửa được bao nhiêu câu?](04_vqa_errors.ipynb) | [vqa/cases.json](../results/vqa/cases.json) |
| [05 · Thắng nhiều câu hơn có đủ không?](05_a2_replay.ipynb) | [vqa/paired_counts.csv](../results/vqa/paired_counts.csv) · [vqa/em_states.csv](../results/vqa/em_states.csv) |

[Kiểm tra cấu hình và SHA-256](review.py) · [Bộ chấm A2](../scripts/replay_final.py) · [Báo cáo](../results/report.pdf)
