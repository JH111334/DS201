# DS201 · Luồng xử lý

| Bước | Mô-đun | Kết quả |
|---|---|---|
| Chuẩn hóa | [Đọc kho](preprocessing/corpus_readers.py) và [xử lý dữ liệu](preprocessing/data_processor.py) | Đơn vị tìm kiếm |
| Mã hóa | [Ảnh](encoders/visual_encoder.py) và [văn bản](encoders/text_encoder.py) | Biểu diễn truy vấn |
| Truy xuất | [Tìm kiếm phẳng](baseline/flat_hybrid_search.py) hoặc [đồ thị](development/topk_graph_search.py) | Ứng viên theo thứ hạng |
| Sinh câu trả lời | [Bằng chứng](development/evidence_packager.py), [suy luận](vqa/vqa_inference_engine.py) và [điều phối](pipeline_orchestrator.py) | Dự đoán theo câu |

Các gói [A96](wiki1421_a96/README.md) và [B64](wiki1421_b64/README.md) phục vụ phân tích trên tập con. [Kết quả cuối](ragaware_final/README.md) kèm dự đoán để [chấm lại A2](../scripts/replay_final.py) trên 20.418 câu.

[Ứng dụng](app.py) · [Giao diện độc lập](demo_ui/README.md) · [Cấu hình thực nghiệm](../results/config/README.md)
