# Hỏi đáp thị giác về văn hóa Việt Nam dựa trên truy hồi đa phương thức, đồ thị tri thức Wiki1421 và mô hình ngôn ngữ thị giác

**DS201 · Deep Learning trong Khoa học Dữ liệu · Nhóm 20 · Trường Đại học Công nghệ Thông tin, ĐHQG-HCM**

[Báo cáo](docs/DS201_Bao_cao.docx) · [Slide PDF](report/DS201_Presentation.pdf) · [PowerPoint](report/DS201_Presentation.pptx) · [Notebook](notebooks/) · [Kết quả CSV](experiment/DS201_VQA_9_Experiments.csv) · [Triển khai](deploy/)

<a id="topic"></a>

## Bài toán

Với một ảnh văn hóa và câu hỏi bằng tiếng Việt, mô hình sinh câu trả lời ngắn. Nhóm đo mức thay đổi khi tinh chỉnh mô hình, bổ sung đoạn trích từ Wiki1421 và dùng quan hệ thực thể để chọn bằng chứng.

## Kiến trúc và dữ liệu

1. **Truy xuất.** Vi-WIT-M2KR dùng dữ liệu WIT tiếng Việt từ Vi-VLM/Vista (nhánh `vi_wit`) và thiết kế bài toán truy xuất theo M2KR. Tập kiểm thử có 1.000 truy vấn trên kho 50.000 đoạn Wikipedia tiếng Việt. Jina-CLIP v2 đạt MRR@10 bằng 0,10440. Xem [bảng đối chiếu](experiment/retrieval/stage1_viwit_summary.csv) và [báo cáo truy xuất](docs/DS201_Retriever.docx).
2. **Chọn bằng chứng.** B1 kết hợp Jina và BM25. B2 xếp lại các đoạn theo thực thể. B3 sử dụng thêm đồ thị. V6-RAFT kết hợp Q3-ViQM và Jina với trọng số 0,55 và 0,45. Các cấu hình Closed-book chỉ sử dụng ảnh và câu hỏi.
3. **Sinh đáp án.** Qwen2.5-VL-3B và CulturalPangea-7B được đánh giá trước và sau khi tinh chỉnh LoRA. Các lượt RAG dùng tối đa bốn đoạn nguồn. Đáp án chuẩn chỉ phục vụ đánh giá.

[VietCultureVQA](data/) có 28.505 tệp ảnh. Repo lưu 25 gói dữ liệu qua Git LFS. Xem [kế hoạch nghiên cứu](docs/DS201_Research_Plan.docx) và [cấu hình Full Test](SourceCode/ragaware_final/configs/full_test.json).

## Chín thực nghiệm trên VietCultureVQA

Mỗi cấu hình trả lời **20.418 câu Test thuộc 4.263 nhóm ảnh**. Bảng sắp theo BERTScore E5 F1 nhân 100. G1 và V6-RAFT cách nhau chưa tới 0,01 điểm E5. V6-RAFT có EM cao nhất.

| Mã | Cấu hình | E5 F1 × 100 | EM (%) | Token F1 (%) | BLEU-4 | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|
| G1 | CulturalPangea-7B + LoRA, không truy hồi | 88,145 | 7,70 | 47,73 | 0,2269 | 0,4452 |
| V6-RAFT | Q3/Jina 55/45 + LoRA RAG-aware | 88,136 | 7,77 | 47,72 | 0,2264 | 0,4455 |
| B2 | RAG + Entity | 87,158 | 5,68 | 44,29 | 0,2052 | 0,4117 |
| B1 | Jina + LoRA RAG-aware | 87,139 | 5,62 | 44,26 | 0,2060 | 0,4110 |
| B3 | Graph + Entity | 87,071 | 5,55 | 43,99 | 0,2037 | 0,4086 |
| Q1 | Qwen2.5-VL-3B + LoRA | 87,000 | 5,49 | 42,92 | 0,1946 | 0,3979 |
| G1+Flat | G1 + tối đa 4 đoạn Wiki1421 | 86,475 | 4,26 | 41,45 | 0,1958 | 0,3831 |
| G0 | CulturalPangea-7B gốc | 79,438 | 0,00 | 13,44 | 0,0207 | 0,1091 |
| Q0 | Qwen2.5-VL-3B gốc | 78,226 | 0,41 | 11,07 | 0,0267 | 0,0985 |

[CSV đầy đủ](experiment/DS201_VQA_9_Experiments.csv) giữ số liệu gốc. Bốn cột sau E5 dùng cách chấm A2. [Báo cáo RAG-aware](docs/DS201_RAG_Aware.docx) và [gói đối chiếu B1–B3](SourceCode/ragaware_final/) còn có BERTScore dùng mBERT tầng 9, khác bộ mã hóa và thang điểm E5 ở bảng trên.

## Tra cứu thực nghiệm

- [Bộ mã hóa](notebooks/01_Retriever_Training.ipynb) và [đồ thị thực thể](notebooks/03_Relation_Extraction.ipynb).
- [CulturalPangea](notebooks/05_Pangea_Inference.ipynb), [Qwen](notebooks/07_Qwen_Inference.ipynb) và [Flat RAG](notebooks/08_Flat_RAG.ipynb). Xem ô cuối của Flat RAG để đối chiếu kết quả theo chủ đề. Khi chạy lại trên Colab, đặt ID thư mục và đường dẫn Drive của bạn ở ô cấu hình.
- [Biên nhận Dev](experiment/receipts/) lưu cấu hình, mã băm và trạng thái từng lượt A96 và B64. [Biên nhận Full Test](SourceCode/ragaware_final/receipts/) đi cùng mã kiểm tra B1–B3.

## Kiểm tra trên CPU

Từ thư mục gốc, dùng Python 3.12 để kiểm tra gói Full Test. Hai lệnh này chỉ dùng thư viện chuẩn.

~~~sh
python -B SourceCode/ragaware_final/verify.py
python -B SourceCode/ragaware_final/score_semantic.py
~~~

Lệnh đầu kiểm SHA-256, cấu hình LoRA, số câu, biên nhận và chênh lệch điểm. Lệnh sau ghép các dòng theo mã câu và tính lại sáu điểm trung bình từ CSV. Xem [hướng dẫn chấm lại](SourceCode/ragaware_final/) nếu có dự đoán gốc hoặc trọng số mBERT. Gói mã này phục vụ đối chiếu kết quả, cần thêm tài sản bên ngoài để chạy lại mô hình.

Để chạy kiểm thử trong môi trường Python riêng, dùng các lệnh sau.

~~~sh
python -m pip install -r SourceCode/demo_ui/requirements.txt pytest
python -m pytest tests -q
~~~

## Demo và triển khai

[Hướng dẫn triển khai Nét Việt](deploy/) gồm cách kiểm tra dữ liệu, chạy thử trên CPU và dùng [bốn bộ trọng số LoRA](deploy/best/). [Demo Streamlit](SourceCode/demo_ui/) cho phép xem riêng quá trình truy xuất và chọn đoạn nguồn.

![Giao diện Nét Việt](deploy/NetViet/verification/netviet.png)

## Cấu trúc dự án

| Thư mục | Nội dung |
|---|---|
| [docs](docs/) | Kế hoạch và báo cáo Word |
| [report](report/) | Slide trình bày và thư mục dành cho bài IEEE |
| [notebooks](notebooks/) | Notebook theo thứ tự xử lý |
| [experiment](experiment/) | Kết quả, bảng đối chiếu và biên nhận Dev |
| [deploy](deploy/) | Mã Nét Việt và trọng số dùng cho triển khai |
| [SourceCode](SourceCode/) | Tiền xử lý, truy xuất, đồ thị, sinh đáp án và đánh giá |
| [data](data/) | Lược đồ, thông tin nguồn và các gói Git LFS |
| [scripts](scripts/) và [tests](tests/) | Công cụ kiểm tra dữ liệu, chấm điểm và kiểm thử |

## Nguồn và giấy phép

[Giấy phép mã nguồn](LICENSE) · [Nguồn dữ liệu](data/SOURCE-NOTICE.md) · [Tài liệu tham khảo](data/THIRD_PARTY_NOTICES.md) · [Nguồn ảnh demo](deploy/NetViet/public/credits.json)
