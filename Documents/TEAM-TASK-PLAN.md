# Phân công chung CS406 và DS201

Cập nhật 21/11/2026. [DS201](https://github.com/JH111334/DS201) là repo làm việc chung. Theo dõi vấn đề và review tại [Issues](https://github.com/JH111334/DS201/issues) và [Pull Requests](https://github.com/JH111334/DS201/pulls). Dùng mốc 08/12 nếu lịch nộp của nhóm vẫn giữ nguyên.

**CS406 bàn giao Flat VQA có trích nguồn. DS201 dùng cùng pipeline và thêm graph theo document.** Hai môn dùng cùng release `wiki-cultural-20261117`, split, retriever, generator và ngân sách bằng chứng cho phép so sánh. Báo cáo và demo được chuẩn bị theo yêu cầu từng môn. [Đặc tả mô hình](TECH-MODELS-STACK-SPECIFICATION.md)

**Phạm vi nhãn.** Dùng ảnh, câu hỏi, đáp án và train/val/test có sẵn trong VietCultureVQA. Wiki bổ sung là kho bằng chứng cho inference. Đáp án tham chiếu để chấm và nhãn cho loss nếu sau này huấn luyện đều lấy từ VietCultureVQA. Giai đoạn này chạy inference trước. Checkout `cc8be795` có câu hỏi và đáp án nhưng chưa thấy qrels truy xuất cho ảnh hay đoạn văn. Bỏ task gán qrels cho kho crawl và dùng VQA EM/F1 làm kết quả chính. [Protocol đánh giá](EXPERIMENTS.md)

## Nền tảng đã có trong DS201

| Hạng mục | Hiện trạng | Phần việc cần làm tiếp |
|---|---|---|
| Canonical ingest và SQL loader | JH111334 đã đưa vào `54955a6`. `0883073` cập nhật ingest và processor để khớp release 17/11. | Dùng lại module, cấu hình thư mục trên máy từng người, chạy validator trên ảnh và văn bản thật. |
| Flat retrieval và graph retrieval | `be9c7e0` có BM25, orchestration, ranker, truy xuất graph và `EvidencePacket`. | Nối index thật và graph pilot. Dùng cùng danh sách tài liệu ứng viên cho thí nghiệm đối chứng. |
| Model stack | `8e89617` có đặc tả. Encoder dense hiện dùng vector sinh từ hash, VQA engine hiện trả theo mẫu. | Tích hợp encoder pretrained và generator thật. Ghi đúng checkpoint SigLIP hoặc SigLIP2, Qwen, và YOLO nếu thử. |
| Kiểm thử | 9 test có sẵn tại `8e89617` đạt trên máy local, gồm kiểm ingest và luồng Flat/Graph bằng fixture. | Kiểm dữ liệu release thật, thử model trên ảnh thật và ghi biên nhận tài nguyên. |

Điểm vào kỹ thuật gồm [canonical ingest](../SourceCode/preprocessing/section_ingest/__main__.py), [script kiểm metadata](../scripts/verify_metadata_ingest.py), [pipeline orchestrator](../SourceCode/pipeline_orchestrator.py), [text encoder](../SourceCode/encoders/text_encoder.py), [visual encoder](../SourceCode/encoders/visual_encoder.py), và [VQA engine](../SourceCode/vqa/vqa_inference_engine.py).

**A1 phần metadata đã xong.** Dùng lại `DS201_Metadata_Test_20261118.zip` của Khang. Đã kiểm 34 checksum trong ZIP và chạy `verify_metadata_ingest.py` với gói đã giải nén. Kết quả `PASS_METADATA_SCOPE` cho 1.421 tài liệu trong registry, 4.810 asset trong registry, 7.041 liên kết tài liệu–ảnh và canonical bundle 40 bài. Số liên kết khóa ngoại mồ côi bằng 0. Gói 40 bài thay cho việc chọn lại 3 bài mẫu.

**A1 ảnh thật và SQL đã đạt ngày 21/11.** Đã giải nén ZIP ảnh đầy đủ và chạy ingest trên cùng 40 tài liệu. Verifier đối chiếu SHA-256, chấp nhận MIME JPEG của container MPO và chỉ chấp nhận đảo kích thước khi EXIF giải thích được. Bundle lưu kích thước pixel gốc. Metadata occurrence giữ kích thước và MIME khai báo từ nguồn. Hai lần xuất bundle có cùng SHA-256 của manifest. PostgreSQL 17.11 đã nạp 40 bài, 1.133 section, 7.549 block, 475 asset, 496 occurrence và 5.629 text unit. View `section_image_context` trả đủ 496 dòng. Hai thủ tục kiểm toàn vẹn đã đạt. 1.449 dòng HOLD nằm trong bundle để audit. Phạm vi kiểm là lát cắt 40 tài liệu.

## Task cho ba thành viên

| Task | Chủ việc → review | Mốc đề xuất | Đầu ra và điều kiện hoàn thành |
|---|---|---|---|
| **A1. Bàn giao metadata và xác minh ảnh thật** | Khang → JH111334 | **Xong 21/11** | ZIP 1.030 tệp ảnh và checksum. Bundle 40 bài đã qua kiểm byte và nạp PostgreSQL. Metadata nguồn và HOLD giữ trong gói bàn giao. |
| **A2. Xuất bộ đánh giá VietCultureVQA** | Khang → JH111334, Minh | **Xuất xong 19/11** | Có `queries.jsonl`, `splits.json` và `answer_refs.jsonl` tách riêng cho 135.645 câu theo split gốc. Chuyển `A2_PILOT_VAL_INFERENCE.zip` cho người chạy. Khang giữ `A2_PILOT_VAL_EVALUATOR.zip` để chấm. Chi tiết gói ở dưới. |
| **B1. Nối index và chạy pilot Flat** | JH111334 → Khang | Pilot 23/11, kết quả 26/11 | Tái sử dụng BM25 và runner SigLIP/SigLIP2. Chạy 16 ảnh/32 đoạn, thử resume một lần và bàn giao vectors, row IDs, ranking và build receipt. Receipt xác nhận đã chạy pretrained encoder trên pixel thật. |
| **B2. Nối Qwen vào luồng VQA** | JH111334 → Minh | 27/11 | Chạy Qwen2.5-VL-3B trên 5 ca đủ bằng chứng và 5 ca thiếu bằng chứng. Xuất `candidate_docs.jsonl`, `EvidencePacket`, câu trả lời, nguồn và cấu hình cho DS201. Ghi backend, peak RAM/VRAM, latency và lỗi. |
| **B3. Thử ReT-2 nguyên bản** | JH111334 → Khang | Tùy tiến độ | Thử trên cùng validation, đối chiếu EM/F1 cuối luồng, lỗi tiếng Việt và tài nguyên. Triển khai sau khi cặp Flat–Graph tối thiểu có thể chạy. |
| **C1. Review đặc trưng văn hóa** | Minh → JH111334 | 25/11 | Chọn khoảng 20 ca val có thực thể dễ nhầm hoặc chi tiết nhỏ. Giữ ảnh toàn khung và dẫn chứng. Nếu hữu ích, bổ sung alias hoặc crop có bbox, ví dụ từ YOLO, rồi so kết quả cùng K. |
| **C2. Xây graph offline pilot** | Minh → Khang | Mẫu 25/11, pilot 29/11 | Từ manifest A1, gộp graph theo 10–20 document. Trích entity/quan hệ có quote, liên kết đúng image–section. Dùng EGTR hoặc bước dự đoán quan hệ riêng bên cạnh bbox YOLO. Giữ trạng thái chưa xác định. |
| **C3. Nối graph với ứng viên Flat** | Minh → JH111334 | 02/12 | Dùng lại graph search và packager hiện có. Xuất `evidence_graph.jsonl` từ cùng candidate list của B2, ghi độ phủ cache, fallback và latency. |
| **A3. Đo lợi ích Wiki và graph** | Khang → cả nhóm | 04–06/12 | Bộ chấm và đối chiếu theo query đã chạy self-test trên 60 câu pilot và 20.343 câu validation. Giữ cùng query test gốc, references, generator và ngân sách. So Flat kho nền với Flat bổ sung Wiki, rồi so Flat với Graph trên cùng Wiki và cùng candidate list. Bàn giao EM/F1, abstention, latency và 8–12 ca lỗi có thể kiểm lại. |
| **D1. Nộp báo cáo và demo** | JH111334 phụ trách CS406, Minh phụ trách DS201, Khang kiểm protocol | 07–08/12 | CS406 trình bày Flat VQA và ca lỗi văn hóa. DS201 trình bày graph theo document và bảng Flat–Graph. Cả hai tái chạy được từ receipt và commit đã pin. |

Cả nhóm dùng nhãn có sẵn. Nếu compute giới hạn, chốt trước một lát cắt cố định từ split gốc và báo số câu chạy thực tế. Review vài lỗi và citation để phân tích kết quả. Với graph pilot, đánh giá Flat và Graph trên cùng phạm vi corpus, rồi ghi độ phủ graph cạnh kết quả.

**Bàn giao A2.** Pilot cố định có 60 query validation và 60 ảnh đã giải mã, mỗi nhóm văn hóa có một câu cho mỗi loại trong 5 loại chính. Các ảnh pilot không trùng SHA với train/test theo manifest nguồn. Gói inference khoảng 15,7 MiB, SHA-256 `e9b71ebe4ba5d53c78ea3bf5bcfd7ac24959cd805d6d46b3e489c994e176ca94`. JH111334 và Minh dùng cùng danh sách ID cho Flat và Graph, rồi trả `predictions.jsonl` gồm `query_id`, `prediction` và `abstained`. Người chấm nối bằng `query_id` với đáp án gốc. Pilot chưa chạy model và chưa kiểm ảnh gần trùng thị giác. Bộ đầy đủ giữ nguyên split tác giả. Có 455 SHA xuất hiện xuyên split theo manifest, cần ghi khi báo kết quả toàn tập. Tệp dữ liệu bàn giao ngoài Git.

## Bàn giao trong một repo

**Gói chạy ngày 21/11.** JH dùng `TEAM_PILOT_60.zip` và [notebook Kaggle](../scripts/TEAM_PILOT_KAGGLE.ipynb). Minh dùng thêm `GRAPH_SQL_40.zip` với bundle kiểm byte, blob ảnh, provenance, section và text unit. Người chấm giữ reference A2 và dùng [protocol](EXPERIMENTS.md). BM25 đã có ứng viên cho 60/60 câu. Qwen đã chạy thử 2/60 câu trên CPU, một câu chạm giới hạn 32 token. Phép thử resume giữ nguyên checksum và thời điểm ghi của hai kết quả. [Số đếm và checksum bàn giao](PILOT-RECEIPT-20261121.json)

- Tạo một issue cho mỗi phần việc. Thêm `[Chung]`, `[CS406]` hoặc `[DS201]` vào tiêu đề để thấy phạm vi. Mỗi issue ghi chủ việc, người review, đầu vào và artifact. PR dẫn lại issue trong DS201.
- Lưu pipeline chung một lần trong DS201. CS406 dùng chế độ `baseline`. DS201 chạy thêm `full_dev` với graph. Giữ commit, model revision, đường dẫn dữ liệu, manifest hash và cấu hình trong biên nhận từng run.
- Máy local 4 GB ưu tiên ingest, review, CPU retrieval và evaluator. Kaggle chạy batch embedding hoặc EGTR. Colab Pro ưu tiên Qwen và căn chỉnh ảnh–section, sau đó dành thời gian cho ReT-2 nếu còn. Lưu checkpoint ngoài runtime để resume.
- Nếu một module còn ở CS406, ghi repo, commit, đường dẫn và người phụ trách trong issue DS201. Port phần cần thiết vào DS201 bằng một PR có review. Dùng một bản triển khai từ thời điểm tích hợp.
