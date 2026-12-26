# Từ truy vấn đến đáp án

[Thiết kế ban đầu](Pipelines/DS201-PIPELINE.pdf) · [Đặc tả module](Foundation/Module/PIPELINE-SPECIFICATION.md) · [Các mốc thực nghiệm](PIPELINE-STATUS.md)

## Chọn tư liệu

[Vi-WIT](../results/config/retrieval.json) đánh giá khả năng tìm đoạn từ ảnh và câu hỏi. Việc chọn tư liệu cho câu trả lời dùng kho [Wiki1421](../results/config/wiki.json). Mỗi đoạn cần giữ được liên hệ với bài, mục và phiên bản để truy ngược nguồn.

| Nhánh kiểm thử | Quyết định |
|---|---|
| B1 | Hợp nhất thứ hạng Jina và BM25. BM25 nhận trọng số 0,15 cho câu hỏi chung và 0,85 khi câu hỏi nêu thực thể. |
| B2 | Xếp lại theo thực thể khớp ở đúng bài và phiên bản. Hai thực thể có hạng tốt nhất nhận trọng số lần lượt 1 và 0,5. |
| B3 | Xét thêm quan hệ kề thực thể. Cạnh được giữ phải có cosine không âm. Điểm cạnh cộng thêm 0,05 chia cho hạng bài. |

[Giới hạn đồ thị](../results/config/stage2.json) gồm 20 đơn vị, 10 bài, 15 nút và 10 quan hệ. [Mã xếp hạng](../SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/graph/wiki1421_retrieval.py) xác định thứ tự trước khi đóng gói bằng chứng. Gắn đúng thực thể chưa đảm bảo đoạn trả lời được thuộc tính mà câu hỏi yêu cầu.

## Nguồn gốc trọng số

- **G0 → G1.** CulturalPangea học LoRA với ảnh và câu hỏi trên 94.884 mẫu. G1+Flat giữ trọng số G1 và bổ sung tư liệu khi suy luận.
- **G1 → B1, B2, B3.** [Học tiếp](../results/config/train.json) trên 2.017 mẫu thuộc 1.234 ảnh trong 127 bước. Ba nhánh dùng cùng bộ trọng số sau lượt này.
- **G0 → V6-RAFT.** [Lịch học với tư liệu](../results/config/generation.json) gồm 5.931 bước trên 94.884 mẫu. Có 10% mẫu ẩn tài liệu. Khi truy xuất, Vi-QM Q3 và Jina đóng góp lần lượt 0,55 và 0,45 vào điểm hợp nhất.

## Chấm đáp án

[Chương trình chấm lại](../scripts/replay_final.py) đối chiếu dự đoán B1–B3 với tham chiếu theo mã câu. [Chương trình đối chiếu ngữ nghĩa](../SourceCode/ragaware_final/score_semantic.py) đọc các điểm đã lưu. Hai bước chạy trên CPU, không cần tải trọng số mô hình. [Giao thức đánh giá](EXPERIMENTS.md) phân biệt điểm từ vựng, điểm ngữ nghĩa và thứ hạng tài liệu.

## Kiểm tra chiều phụ thuộc

[Hợp đồng phân tầng](arch-layers.json) cho phép mỗi mô-đun nhập mô-đun cùng tầng hoặc có `rank` thấp hơn. Tên mô-đun ứng với đường dẫn tính từ gốc repo. Tệp `__init__.py` nhận tên của gói.

[Bộ điều phối](../SourceCode/pipeline_orchestrator.py) gọi các nhánh truy xuất và suy luận. [DataProcessor](../SourceCode/preprocessing/data_processor.py) tạo pipeline từ dữ liệu đã nạp nên nằm cao hơn bộ điều phối. Các hàm đọc dữ liệu và nhập từng mục vẫn ở tầng thấp. Các bản chạy A96, B64, demo và bộ chấm cuối có gốc import riêng.

[Trình kiểm tra](../scripts/check_architecture.py) dùng thư viện chuẩn Python để phân tích import tĩnh, kể cả trong thân hàm. Mỗi mô-đun thuộc đúng một tầng. Danh sách `import_roots` mô tả thứ tự tìm tên ngắn trong từng gói. Số cặp phụ thuộc phân biệt có thể khác số câu lệnh import. Lệnh nạp mã động không thuộc phạm vi kiểm tra.

Từ thư mục gốc, chạy `python scripts/check_architecture.py` và [bộ kiểm thử](../tests/test_architecture.py) để kiểm tra trên bản clone mới. Với môi trường có `arch-check`, chạy `python scripts/check_architecture.py --install` sau khi nhận hoặc sửa hợp đồng. Lệnh này đồng bộ riêng `.agents/arch-layers.json` trên máy. Sau đó chạy `arch-check --path . --strict` qua CLI cục bộ. Nếu bản cục bộ đã cũ, kiểm thử sẽ báo sai lệch.
