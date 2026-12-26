# DS201 · Hỏi đáp ảnh văn hóa Việt Nam

**Deep Learning trong Khoa học Dữ liệu** · Hoàng Nguyễn Minh Khang, Huỳnh Lâm Bảo Khang, Phạm Ngọc Minh

[Chạy nhanh](#quick-start) · [Notebook](notebooks/README.md) · [Kết quả](results/README.md) · [Báo cáo PDF](results/report.pdf) · [LaTeX](results/latex/main.tex) · [Cấu hình](results/config/README.md) · [Mã nguồn](SourceCode/README.md)

<a id="topic"></a>

## Bài toán

Hỏi đáp ảnh văn hóa Việt Nam đòi hỏi mô hình nhận diện chủ thể trong ảnh và chọn đúng thông tin mà câu hỏi yêu cầu. Thí nghiệm khảo sát hai cách sử dụng tư liệu ngoài, gồm bổ sung đoạn văn khi suy luận và huấn luyện bộ sinh cùng bằng chứng truy xuất.

Trên **20.418 câu kiểm thử**, CulturalPangea sau LoRA đạt **47,73% Token F1** khi chỉ nhận ảnh và câu hỏi. Đưa tài liệu vào lúc suy luận làm điểm giảm còn 41,45%. Học cùng tài liệu từ đầu đưa V6-RAFT trở lại 47,72%.

[![Token F1 của chín cấu hình hỏi đáp](results/overview.svg)](results/vqa/models.csv)

<a id="quick-start"></a>

## Chạy nhanh trên CPU

Từ thư mục gốc với Python 3.12, kiểm tra SHA-256 và đối chiếu bảng tổng hợp bằng thư viện chuẩn. Các notebook lưu sẵn kết quả để đọc trực tiếp.

```bash
python -B notebooks/review.py
python -B -m unittest discover -s notebooks
python -B scripts/replay_final.py
python -B SourceCode/ragaware_final/score_semantic.py
```

`scripts/replay_final.py` chấm lại EM và Token F1 cho B1–B3 từ [dự đoán từng câu](SourceCode/ragaware_final/results/201FINAL.csv). Lệnh cuối đối chiếu ROUGE-L và BERTScore mBERT tầng 9 đã lưu. Bảng chính dùng multilingual-e5-small tầng 12 cho cột E5.

Bộ kiểm thử tích hợp dùng NumPy, Pillow và các [phụ thuộc của ứng dụng](SourceCode/demo_ui/requirements.txt). Chạy từ gốc repo sau khi cài các phụ thuộc.

```bash
python -B -m unittest discover -s tests
```

<a id="notebooks"></a>

## Từ dữ liệu đến đánh giá

| Thí nghiệm | Notebook | Kết quả hoặc cấu hình |
|---|---|---|
| Vi-WIT | [Bộ mã hóa và mẫu âm](notebooks/01_viwit_retrieval.ipynb) | [8 hệ thống, 16 lượt test](results/retrieval/summary.csv) |
| Wiki1421 | [Vùng ảnh, thực thể và RRF](notebooks/02_wiki1421_evidence.ipynb) | [Ngưỡng và ngân sách đồ thị](results/config/stage2.json) |
| LoRA | [Lịch học và đường loss](notebooks/03_lora_training.ipynb) | [127 bước học tiếp từ G1](results/config/train.json) |
| VietCultureVQA | [Phân tích lỗi theo nhóm](notebooks/04_vqa_errors.ipynb) | [9 cấu hình, 20.418 câu](results/vqa/models.csv) |
| Đối chiếu | [Chấm lại từng câu](notebooks/05_a2_replay.ipynb) | [B1–B3 và các lát cắt](results/vqa/graph.json) |

## Kiến trúc hệ thống

```text
Ảnh + câu hỏi → mã hóa → danh sách đoạn → hợp nhất thứ hạng
Wiki1421 → thực thể và quan hệ → xếp lại → tối đa bốn đoạn
Ảnh + câu hỏi + đoạn được chọn → CulturalPangea → đáp án hoặc từ chối
Dự đoán + đáp án chuẩn → EM, Token F1, BLEU-4, ROUGE-L, E5
```

[Vi-WIT](results/config/retrieval.json) đo khả năng tìm một đoạn trong 50.000 ứng viên. Khi chuyển sang hỏi đáp, bộ truy xuất tìm trong [34.977 đơn vị của Wiki1421](results/config/wiki.json). Việc chọn bằng chứng diễn ra trước khi bộ chấm đọc đáp án chuẩn. Mã Q1 chỉ Vi-QM ở thí nghiệm truy xuất và Qwen đã tinh chỉnh ở bảng hỏi đáp.

## Cơ chế học và chọn bằng chứng

| Nhánh | Dữ liệu và tham số học | Thông tin khi giải mã |
|---|---|---|
| [Q1 và G1](results/config/generation.json) | Qwen hoặc CulturalPangea, LoRA Q/K/V/O với r = 16, α = 32, dropout 0,05. Một lượt BF16, 94.884 mẫu, 5.931 cập nhật. | G1 đọc ảnh và câu hỏi. Flat dùng lại G1, thêm tài liệu. |
| [B1–B3](results/config/full_test.json) | Học tiếp từ G1 trên 2.017 mẫu thuộc 1.234 ảnh. Cùng adapter ở bước 127. | B1 kết hợp Jina và BM25. B2 xếp lại theo thực thể. B3 đi thêm một cạnh. |
| [V6-RAFT](results/config/generation.json) | Từ G0, 90% mẫu có tối đa bốn đoạn, 10% ẩn tài liệu. | Vi-QM Q3 và Jina đóng góp 55% và 45% vào điểm hợp nhất. |

Mỗi danh sách cộng **w/(60 + hạng)** cho đoạn có mặt. B1–B3 giữ 20 ứng viên, tối đa 10 bài rồi giới hạn bằng chứng ở 1.024 token. Khi học, chỉ token đáp án tham gia hàm mất mát. [Cấu hình đồ thị](results/config/stage2.json) · [Loss Qwen](results/training/qwen.csv) · [Loss CulturalPangea](results/training/pangea.csv)

## Kết quả thực nghiệm và đối chứng

| Nhánh | E5 × 100 | EM (%) | Token F1 (%) | BLEU-4 |
|---|---:|---:|---:|---:|
| G1 | 88,145 | 7,70 | 47,73 | 0,2269 |
| G1 + Flat | 86,475 | 4,26 | 41,45 | 0,1958 |
| B2 | 87,158 | 5,68 | 44,29 | 0,2052 |
| B3 | 87,071 | 5,55 | 43,99 | 0,2037 |
| V6-RAFT | 88,136 | 7,77 | 47,72 | 0,2264 |

V6-RAFT khớp chính xác thêm 14 câu so với G1. Tuy vậy, [chênh lệch E5](results/vqa/report_ci.csv) là −0,009 điểm với KTC 95% từ −0,057 đến 0,041. Trong [12 chủ đề](results/vqa/topics.csv), Flat đều thấp hơn G1. Thể thao giảm nhiều nhất, 7,82 điểm phần trăm Token F1.

[Đường loss huấn luyện](results/training/loss.svg) · [Cấu hình bộ sinh](results/config/generation.json) · [Từng bước giải mã](results/config/full_test.json)

**B1 thắng nhiều câu hơn nhưng B2 có điểm trung bình cao hơn.** Trong [đối chiếu từng câu](results/vqa/paired_counts.csv), Token F1 của B1 cao hơn ở 3.923 câu, bằng nhau ở 12.608 câu và thấp hơn ở 3.887 câu. Tính cả độ lớn chênh lệch, B2 nhỉnh hơn 0,033 điểm phần trăm. [Chấm lại trên CPU](notebooks/05_a2_replay.ipynb)

Khi B1 trả lời sai, B2 khớp đáp án ở 194 câu. B3 giữ được 81 trong số đó, đồng thời trả lời đúng 201 câu mà cả hai nhánh kia đều sai. [Bảng tám trạng thái](results/vqa/em_states.csv) tách các trường hợp này theo Exact Match.

## Hạn chế và đánh đổi

[1.026 câu có ảnh trùng byte với tập học](results/vqa/g1_vs_flat_unseen_breakdown.csv). Trên 19.392 câu còn lại, B2 đạt 44,24% còn B3 đạt 43,89%. B3 giải mã theo lô 32 thay vì từng câu, nên mức chênh chưa tách được ảnh hưởng của đồ thị. Chỉ 35/20.418 cặp Flat và V6 có cùng danh sách mã đoạn theo đúng thứ tự. So sánh này thay đổi cả bộ truy xuất và bộ sinh.

[Đối chứng Dev A96 và B64](results/vqa/dev.csv) dùng mẫu nhỏ để chọn ngân sách và khảo sát sai số. Các điểm Dev được lưu riêng với bảng test. [Nguồn dữ liệu](data/DATA-CARD.md) · [Giấy phép MIT](LICENSE)

<a id="documents"></a>

## Tài liệu và mã nguồn

[Pipeline](Documents/Pipelines/DS201-PIPELINE.pdf) · [Kiến trúc](Documents/ARCHITECTURE.md) · [Dữ liệu](data/DATA-CARD.md) · [Thiết kế thực nghiệm](Documents/EXPERIMENTS.md) · [Quyết định](Documents/DECISIONS.md) · [Tiến độ](Documents/PROGRESS.md) · [Cộng tác](Documents/COLLABORATION.md) · [Nguồn và giấy phép](Documents/THIRD_PARTY_NOTICES.md)

[Tài liệu tham khảo](Reference/README.md) · [Hồ sơ kiểm tra](Receipts/README.md) · [Hướng dẫn đóng góp](.github/CONTRIBUTING.md)

<a id="team"></a>

[Hoàng Nguyễn Minh Khang](https://github.com/JH111334) · [Huỳnh Lâm Bảo Khang](https://github.com/khanghl) · [Phạm Ngọc Minh](https://github.com/choeee766)

[Phân tích A96](Documents/Wiki1421-A96/RESULTS.md) · [Phân tích B64](Documents/Wiki1421-B64/RESULTS.md) · [Bộ chấm A2](scripts/replay_final.py) · [Kiểm thử](tests/)

[Mã huấn luyện và mặt nạ nhãn](SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/ServiceAdapters/pangea_train.py) · [Trạng thái sau 127 bước](SourceCode/ragaware_final/receipts/train.json) · [Chọn vùng ảnh](SourceCode/wiki1421_b64/gv/scripts/gv_visual_graph/NB1_EXTRACT_ENTITIES.ipynb) · [Trích quan hệ](SourceCode/wiki1421_b64/gv/scripts/gv_visual_graph/NB2_EXTRACT_RELATIONS.ipynb)
