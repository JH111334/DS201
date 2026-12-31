# Multimodal Graph Retrieval for Visual Question Answering on Vietnamese Culture

**Truy xuất dựa trên Đồ thị Đa phương thức cho bài toán Hỏi đáp thị giác về văn hóa Việt Nam**

<a id="team"></a>

| Thông tin | Nội dung |
|---|---|
| Trường | Trường Đại học Công nghệ Thông tin, Đại học Quốc gia Thành phố Hồ Chí Minh (UIT, ĐHQG-HCM) |
| Khoa | Khoa học và Kỹ thuật thông tin |
| Môn học | DS201 – Deep Learning trong Khoa học Dữ liệu |
| Giảng viên hướng dẫn | Nguyễn Tấn Hoàng Phước |
| Sinh viên thực hiện | [Hoàng Nguyễn Minh Khang](https://github.com/JH111334), [Huỳnh Lâm Bảo Khang](https://github.com/khanghl) và [Phạm Ngọc Minh](https://github.com/choeee766) |

[Báo cáo trong repo](results/report.pdf) · [Slide](https://www.canva.com/d/9JbEFpiOfrNaZb6) · [Notebook chấm lại](notebooks/05_a2_replay.ipynb) · [Demo](SourceCode/demo_ui/README.md) · [Chạy trên CPU](#quick-start) · [Kết quả](results/README.md) · [Tái lập](#notebooks)

<a id="topic"></a>

## Từ một thực thể đến bốn đoạn bằng chứng

Trong một dự đoán trên VietCultureVQA, mô hình trả lời “Mâm ngũ quả” khi xếp hạng đoạn theo thực thể và “Mâm ngũ quả Tết” khi duyệt thêm quan hệ. Ở một câu khác, đáp án đúng “Đua bò Bảy Núi” lại rút thành “Đua bò”. Hai trường hợp trong [tệp dự đoán](SourceCode/ragaware_final/results/201FINAL.csv) đặt ra câu hỏi chính của đồ án. **Sau khi xếp hạng theo thực thể, lần theo một cạnh của đồ thị có giúp trả lời đúng hơn không?**

<a id="architecture"></a>

1. [Xây dựng đồ thị ngoại tuyến](results/config/wiki.json). Từ 1.421 bài Wikipedia tiếng Việt, hệ thống tách 15.006 đoạn để trích thực thể và quan hệ, đồng thời lập chỉ mục cho 34.977 đơn vị tìm kiếm. Mỗi câu dẫn gắn với vị trí trong phiên bản bài để có thể tìm lại văn bản gốc.
2. [Tìm bài và đoạn ứng viên](results/config/full_test.json). Hệ thống kết hợp thứ hạng của Jina-CLIP v2 và BM25 bằng [Reciprocal Rank Fusion (RRF)](https://doi.org/10.1145/1571941.1572114) có trọng số. Mỗi danh sách đóng góp `trọng số / (60 + thứ hạng)`. Jina có trọng số 1. BM25 nhận 0,15 với câu hỏi chung và 0,85 với câu hỏi nêu thực thể. Từ 20 đoạn đầu, hệ thống chọn tối đa 10 bài để xác định phạm vi đồ thị.
3. [Xếp lại theo thực thể và duyệt một cạnh][graph]. Bộ chọn dùng tối đa hai thực thể có thứ hạng tốt nhất trong đoạn. Với bí danh mơ hồ, [ngưỡng cosine](results/config/stage2.json) là 0,35 và khoảng cách tối thiểu với ứng viên kế tiếp là 0,03. Bước mở rộng xét tối đa 15 nút và 10 quan hệ. Một cạnh có căn cứ có thể dẫn đến đoạn ngoài 20 ứng viên ban đầu trong cùng bài đã chọn.
4. [Ghép bằng chứng][pack]. Hệ thống loại đoạn trùng, kiểm tra [câu dẫn][source] sau khi ghép và giữ tối đa bốn đoạn trong 1.024 token. Nếu không thêm được đoạn hợp lệ qua cạnh, hệ thống dùng lại ngữ cảnh theo thực thể. [CulturalPangea-7B](https://huggingface.co/neulab/CulturalPangea-7B) nhận ảnh, câu hỏi và các đoạn đã chọn, sinh tối đa 128 token mới.

```mermaid
flowchart TD
    W["Wikipedia tiếng Việt"] --> I["Chỉ mục đoạn"]
    W --> G["Đồ thị vùng ảnh, thực thể và quan hệ"]
    Q["Ảnh và câu hỏi"] --> H["Jina + BM25"]
    I --> H
    H --> B1["B1 · Giữ thứ hạng kết hợp"]
    B1 --> B2["B2 · Xếp lại theo thực thể"]
    G --> B2
    B2 --> B3["B3 · Duyệt một cạnh và tìm câu dẫn"]
    B1 --> P["Tối đa 4 đoạn cho mỗi cấu hình"]
    B2 --> P
    B3 --> P
    P --> A["CulturalPangea-7B với cùng bộ trọng số LoRA"]
    Q --> A
```

*B1, B2 và B3 là ba điểm dừng của cùng quy trình truy xuất. Mỗi lượt sinh dùng ngữ cảnh của một bộ chọn. Các đoạn từ ba nhánh được đánh giá riêng.*

## Kết quả trên 20.418 câu hỏi VietCultureVQA

Ba hàng đầu dùng chung trọng số sau 127 bước tinh chỉnh tiếp. Hai hàng cuối là các mốc đối chiếu dùng CulturalPangea đã học với ảnh và câu hỏi trước khi tinh chỉnh tiếp.

| Cách chọn tư liệu | Bộ sinh | EM (%) | Token F1 (%) | BERTScore F1 (×100) |
|---|---|---:|---:|---:|
| Kết hợp Jina và BM25 (B1) | LoRA với tài liệu | 5,62 | 44,26 | 87,139 |
| Xếp lại theo thực thể (B2) | Như B1 | **5,68** | **44,29** | **87,158** |
| Mở rộng theo quan hệ (B3) | Như B1 | 5,55 | 43,99 | 87,071 |
| Chỉ ảnh và câu hỏi (G1) | LoRA ban đầu | 7,70 | 47,73 | 88,145 |
| Thêm tài liệu khi suy luận (G1+Flat) | Cùng trọng số G1 | 4,26 | 41,45 | 86,475 |

Chữ đậm chỉ điểm cao nhất **trong ba bộ chọn cùng trọng số**. [Bộ chấm A2][score] giữ dấu tiếng Việt khi tính khớp chính xác (EM) và Token F1. [BERTScore](https://arxiv.org/abs/1904.09675) dùng tầng 12 của [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small). [Cấu hình chấm](results/config/generation.json) không dùng trọng số IDF và không hiệu chỉnh theo điểm nền.

- **Thêm thực thể.** B2 cao hơn B1 0,03 điểm phần trăm Token F1. Khoảng tin cậy 95% từ −0,19 đến +0,26 chứa 0.
- **Duyệt thêm quan hệ.** Ngữ cảnh thay đổi ở [20.094 câu](results/vqa/graph.json). So với B2, B3 có thêm 271 câu khớp chính xác nhưng mất 297 câu từng khớp. Token F1 giảm 0,30 điểm phần trăm, khoảng tin cậy 95% từ −0,57 đến −0,04.
- **Giới hạn của đối chứng.** B1 và B2 giải mã từng câu, B3 theo lô 32. Trong [324 câu có cùng văn bản](SourceCode/ragaware_final/README.md), hai cấu hình B2 và B3 vẫn trả lời khác nhau ở hai câu. Chưa thể tách riêng tác động của việc duyệt cạnh khỏi thay đổi khi giải mã.

[Điểm chín cấu hình](results/vqa/models.csv) · [So sánh theo cặp](results/vqa/paired_counts.csv) · [Khoảng tin cậy](results/vqa/report_ci.csv) · [Trạng thái EM](results/vqa/em_states.csv) · [Theo chủ đề](results/vqa/topics.csv)

<a id="quick-start"></a>

## Chạy thử trên CPU

Chạy từ thư mục gốc với Python 3.12. Trên Windows, nếu `python` trỏ đến phiên bản khác, thay `python` bằng `py -3.12` trong các lệnh dưới đây. Lệnh sau đọc đúng hai ví dụ mở đầu từ CSV, theo thứ tự đáp án chuẩn, dự đoán B2 và dự đoán B3.

```bash
python -B -c "import csv; f=open('SourceCode/ragaware_final/results/201FINAL.csv',encoding='utf-8-sig'); print([(r['reference'],r['B2'],r['B3']) for r in csv.DictReader(f) if r['query_id'].startswith(('vqa:f4ea0d2d','vqa:9d843000'))])"
```

Các lệnh sau chỉ dùng thư viện chuẩn và dữ liệu lưu trong repo.

```bash
python -B notebooks/review.py
python -B -m unittest discover -s notebooks
python -B scripts/replay_final.py
python -B SourceCode/ragaware_final/score_semantic.py
```

[Chấm lại A2](scripts/replay_final.py) ghép theo `query_id` và trả về cặp EM, Token F1 trên thang 0–1 cho mỗi nhánh. Ví dụ B3 đạt khoảng `[0.05554, 0.43989]`. Nhân 100 để đối chiếu với bảng trên.

[Lệnh cuối](SourceCode/ragaware_final/score_semantic.py) kiểm tra điểm ROUGE-L và BERTScore **mBERT tầng 9** đã lưu. Cột BERTScore trong bảng chính dùng **E5 tầng 12**. Hai bộ điểm có mô hình chấm khác nhau.

Các kiểm thử tích hợp còn kiểm tra [mã câu trùng, đảo dự đoán và lô cuối](tests/test_replay_final.py). Chạy trong môi trường Python riêng.

```bash
python -m pip install -r SourceCode/demo_ui/requirements.txt
python -B -m unittest discover -s tests
```

<a id="notebooks"></a>

## Tái lập thí nghiệm

| Thành phần | Nội dung có thể kiểm tra |
|---|---|
| [SourceCode](SourceCode/README.md) | [Gói thí nghiệm cuối](SourceCode/ragaware_final/README.md), [bộ chọn][graph], [truy nguyên câu dẫn][source] và [ghép ngữ cảnh][pack] |
| [results/config](results/config/README.md) | [Xếp hạng](results/config/stage2.json), [LoRA](results/config/adapter_config.json), [lịch học](results/config/train.json) và [giải mã](results/config/full_test.json) |
| [notebooks](notebooks/README.md) | Năm notebook về [Vi-WIT](notebooks/01_viwit_retrieval.ipynb), [Wiki1421](notebooks/02_wiki1421_evidence.ipynb), [huấn luyện](notebooks/03_lora_training.ipynb), [lỗi hỏi đáp](notebooks/04_vqa_errors.ipynb) và [chấm lại](notebooks/05_a2_replay.ipynb) |
| [scripts](scripts/) và [tests](tests/) | [Chấm dự đoán](scripts/replay_final.py), [kiểm thử dữ liệu ghép cặp](tests/test_replay_final.py) và [kiến trúc](scripts/check_architecture.py) |
| [Documents](Documents/ARCHITECTURE.md) | [Thiết kế thực nghiệm](Documents/EXPERIMENTS.md), [kiểm định 96 câu](Documents/Wiki1421-A96/RESULTS.md), [kiểm định 64 câu](Documents/Wiki1421-B64/RESULTS.md) và [tiến độ](Documents/PROGRESS.md) |

**Huấn luyện.** G1 học một lượt trên 94.884 mẫu với ảnh và câu hỏi. B1–B3 dùng chung [bộ trọng số học tiếp][train] từ G1 trên 2.017 mẫu, gồm cả trường hợp có đoạn hỗ trợ lẫn trường hợp chỉ có nhiễu. LoRA cập nhật các phép chiếu Q, K, V, O với hạng 16, α = 32 và dropout 0,05. Chỉ token đáp án tham gia hàm mất mát. Với một mẫu mỗi lô nhỏ và tích lũy 16 lô, 126 lần cập nhật đủ lô và một lần cuối với một mẫu tạo thành [127 bước](SourceCode/ragaware_final/receipts/train.json).

**Phạm vi tái lập.** Các tệp dự đoán đủ để chấm lại EM và Token F1 cho ba nhánh trên CPU. Các mô-đun trong thư mục `runtime` là phần mã trích từ lượt chạy gốc. Muốn sinh lại đáp án cần chuẩn bị ảnh, chỉ mục, đồ thị, trọng số và môi trường chạy mô hình. [Demo tại máy](SourceCode/demo_ui/README.md) hiển thị tư liệu và câu dẫn trước bước sinh đáp án. Gói demo có hướng dẫn dữ liệu riêng.

<a id="documents"></a>

## Nguồn dữ liệu và tài liệu tham khảo

### Dữ liệu

- [Viet Cultural VQA](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa) cung cấp ảnh, câu hỏi và đáp án tiếng Việt. Trang dữ liệu hướng dẫn trích dẫn [VietMEAgent](https://arxiv.org/abs/2511.09058). Tập kiểm thử có 20.418 câu thuộc 4.263 nhóm ảnh. [1.026 câu](results/vqa/g1_vs_flat_unseen_breakdown.csv) dùng ảnh trùng byte với tập học. Xem [hồ sơ dữ liệu](data/DATA-CARD.md).
- [Wikipedia tiếng Việt](https://vi.wikipedia.org/) cung cấp tư liệu cho Wiki1421. [Vi-WIT](results/config/retrieval.json) lấy từ [Vi-VLM/Vista](https://huggingface.co/datasets/Vi-VLM/Vista) và dùng cho phép đo truy xuất đoạn riêng.

### Phương pháp

- [mKG-RAG](https://doi.org/10.1145/3805712.3809680), Xu Yuan, Liangbo Ning, Qingqing Ye, Wenqi Fan và Qing Li, SIGIR 2026, tr. 2274–2285. Nhóm tham khảo thiết kế truy xuất hai giai đoạn. Trên Wiki1421, nhóm so sánh việc dừng ở thực thể với việc duyệt thêm một cạnh để tìm đoạn nguồn. [Bản arXiv](https://arxiv.org/abs/2508.05318) · [Mã của tác giả tại phiên bản nhóm tham khảo](https://github.com/xandery-geek/mKG-RAG/tree/e9cc3f5728bb8cf1d3904614532a7345db0f0f47) · [Mã phiên bản và giấy phép](Reference/upstream.json)
- [Jina-CLIP v2](https://arxiv.org/abs/2412.08802) cung cấp biểu diễn ảnh và văn bản để tìm ứng viên. Cả ba bộ chọn đều xuất phát từ [cùng danh sách kết hợp với BM25](results/config/full_test.json).
- [LoRA](https://arxiv.org/abs/2106.09685) cho phép tinh chỉnh bộ sinh bằng các ma trận hạng thấp. [RAFT](https://arxiv.org/abs/2403.10131) gợi ý cách huấn luyện với tài liệu gây nhiễu. Nhánh [V6-RAFT](results/config/generation.json) học từ mô hình gốc với nguồn Vi-QM và Jina, riêng biệt với thí nghiệm B1–B3.

<details>
<summary>BibTeX cho bài mKG-RAG tại SIGIR 2026</summary>

```bibtex
@inproceedings{yuan2026mkgrag,
  author    = {Xu Yuan and Liangbo Ning and Qingqing Ye and Wenqi Fan and Qing Li},
  title     = {{mKG-RAG}: Leveraging Multimodal Knowledge Graphs in Retrieval-Augmented Generation for Knowledge-intensive {VQA}},
  booktitle = {Proceedings of the 49th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year      = {2026},
  pages     = {2274--2285},
  doi       = {10.1145/3805712.3809680}
}
```

</details>

[BibTeX của báo cáo trong repo](results/latex/references.bib) · [LaTeX](results/latex/main.tex) · [Tài liệu tham khảo](Reference/README.md) · [Nguồn và quyền sử dụng](Documents/THIRD_PARTY_NOTICES.md) · [Giấy phép mã nguồn](LICENSE) · [Cộng tác](Documents/COLLABORATION.md)

[graph]: SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/graph/wiki1421_retrieval.py
[source]: SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/evidence/wiki1421_graph_evidence.py
[pack]: SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/evidence/wiki1421_packets.py
[train]: SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/ServiceAdapters/pangea_train.py
[score]: SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py
