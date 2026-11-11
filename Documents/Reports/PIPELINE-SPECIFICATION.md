# DS201 - Kiến Trúc Pipeline và Đặc Tả Module Hệ Thống
**Đề tài:** Truy xuất tài nguyên đa phương thức và Trả lời câu hỏi thị giác di sản văn hóa Việt Nam (Multimodal Cultural Retrieval & Evidence-Grounded VQA)  
**Bộ dữ liệu:** `Viet-Cultural-VQA` (28.505 tệp ảnh trên đĩa; 27.461 tài nguyên ảnh duy nhất)  
**Hệ quy chiếu chuẩn:** Kế thừa trực tiếp từ đề tài `DS335-VLM-Research` và chuẩn `SemEval 2027` (Lược đồ PostgreSQL `semeval` v2.2, bộ thu thập `semeval_crawl` v0.2.1)  
**Thời gian cập nhật:** Tháng 11/2026

---

## PHẦN 1: KIẾN TRÚC PIPELINE — BẢN BASELINE FLAT-HYBRID VÀ FULL DEVELOPMENT TOP-K GRAPH SEARCH

Hệ thống được thiết kế theo nguyên tắc phân tách ranh giới rõ ràng, kế thừa toàn diện các kết quả đã chuẩn hóa của **DS335 / SemEval**, phân định làm 2 giai đoạn phát triển:
1. **Pipeline Baseline (Flat-Hybrid Retrieval):** Kết hợp tìm kiếm từ khóa kinh điển (BM25) và vector nhúng đặc trưng phẳng (BGE-M3 + SigLIP/HSV) trên toàn bộ kho tài liệu và hình ảnh; hòa điểm xếp hạng tài liệu bằng Reciprocal Rank Fusion (RRF); chuyển trực tiếp sang khối VQA ban đầu.
2. **Pipeline Full Development (Top-K Graph Search / mKG-RAG):** Từ danh sách Top-K documents tiềm năng nhất của bộ lọc Flat-Hybrid, khởi tạo đồ thị con đa phương thức cục bộ (local multimodal subgraph) từ các bảng thực thể và quan hệ SemEval; thực hiện thuật toán duyệt đồ thị có giới hạn (Bounded BFS / PPR) để mở rộng ngữ cảnh, đóng gói gói bằng chứng cấu trúc cao (`EvidencePacket`) và cấp cho mô hình VLM trả lời có dẫn chứng, triệt tiêu hiện tượng ảo giác (hallucination).

```
========================================================================================================
                                 LUỒNG KIẾN TRÚC TỔNG THỂ DS201
========================================================================================================

+------------------------------------------------------------------------------------------------------+
| 1. PHIÊN BẢN BASELINE — TRUY XUẤT FLAT-HYBRID (BM25 + DENSE VECTOR EMBEDDING)                        |
+------------------------------------------------------------------------------------------------------+
|  [OFFLINE INDEXING]                                                                                  |
|  Kho SemEval v2.2        Section Ingest           Đa Vector Encoders          Lập Chỉ Mục Phẳng      |
|  +----------------+     +-------------------+    +--------------------+      +--------------------+  |
|  | 28.505 ảnh gốc | --> | Bóc tách section, | -> | Text: BGE-M3 1024D | ---> | BM25 Text Inverted |  |
|  | Canonical JSONL|     | block, text units |    | Image: SigLIP 768D |      | Qdrant/Numpy Index |  |
|  +----------------+     +-------------------+    +--------------------+      +--------------------+  |
|                                                                                         |            |
|  [ONLINE QUERY]                                                                         v            |
|  Câu hỏi & Ảnh         Mã hóa Đa phương thức      Flat-Hybrid Search (RRF)    VQA Baseline & UI      |
|  +----------------+     +-------------------+    +--------------------+      +--------------------+  |
|  | Question Text  | --> | Embedding câu hỏi | -> | Song song BM25     | ---> | Ghép Context phẳng |  |
|  | Query Image    |     | và ảnh truy vấn   |    | và Cosine Vector   |      | Trả lời VQA sơ bộ  |  |
|  +----------------+     +-------------------+    +--------------------+      +--------------------+  |
+------------------------------------------------------------------------------------------------------+
                                                    |
                              Top-K Documents Chuyển Giao (K = 5..10)
                                                    v
+------------------------------------------------------------------------------------------------------+
| 2. PHIÊN BẢN FULL DEVELOPMENT — DUYỆT ĐỒ THỊ TRÊN TOP-K DOCUMENTS (mKG-RAG) & VQA ENGINE             |
+------------------------------------------------------------------------------------------------------+
|  Phase 1: Subgraph Extraction    Phase 2: Bounded Graph Search    Phase 3: Evidence Packager         |
|  +----------------------------+  +-----------------------------+  +--------------------------------+ |
|  | Lấy thực thể, quan hệ và   |->| Duyệt BFS/PPR đa phương thức|->| Đóng gói Top-K quote spans,    | |
|  | visual objects của Top-K doc| | mở rộng ngữ cảnh câu hỏi    |  | bounding boxes & quan hệ JSON  | |
|  +----------------------------+  +-----------------------------+  +--------------------------------+ |
|                                                                                  |                   |
|                                  Phase 4: Evidence-Grounded VLM Answering        v                   |
|                                  +-----------------------------------------------------------------+ |
|                                  | Mô hình VLM/LLM suy luận trên Evidence Packet -> Trả lời có     | |
|                                  | bằng chứng xác thực hoặc Từ chối trả lời (Abstain)              | |
|                                  +-----------------------------------------------------------------+ |
+------------------------------------------------------------------------------------------------------+
```

---

## PHẦN 2: BẢNG TỔNG HỢP 6 MODULE HỆ THỐNG KÈM INPUT VÀ OUTPUT

Hệ thống kế thừa cấu trúc phân rã 6 module từ `DS335 / SemEval`, chuẩn hóa các cổng giao tiếp vào/ra:

| Tên Module | Chức năng cốt lõi | Đầu vào kỹ thuật (Input) | Đầu ra kỹ thuật (Output) |
| :--- | :--- | :--- | :--- |
| **Module 1: Preprocessing & SemEval Data Ingest** | Chuẩn hóa Unicode NFC, bóc tách cấu trúc tài liệu SemEval, định danh ảnh bằng SHA-256, nạp 6 bảng cấu trúc vào PostgreSQL `semeval` v2.2. | • Kho 28.505 ảnh gốc.<br>• Canonical JSONL từ `semeval_crawl` v0.2.1.<br>• Bộ chú thích VQA và tri thức văn hóa. | • 6 bảng CSDL: `documents`, `document_sections`, `document_blocks`, `text_units`, `document_images`, `image_assets`.<br>• Tệp bundle sạch và manifest kiểm toán. |
| **Module 2: Multimodal Feature & Text Encoders** | Trích xuất vector đặc trưng ngữ nghĩa cho các đoạn trích văn bản và hình ảnh; hỗ trợ trích xuất HSV Histogram cho baseline kinh điển. | • Các đoạn trích văn bản `text_units`.<br>• Tệp ảnh `image_assets` đã khử trùng. | • Vector văn bản 1024D (BGE-M3).<br>• Vector thị giác 768D (SigLIP) hoặc 512D (HSV).<br>• Chỉ mục từ vựng BM25. |
| **Module 3: Flat-Hybrid Retrieval Engine** | **Pipeline Baseline:** Thực hiện tìm kiếm kết hợp song song giữa BM25 lexical và vector similarity; hòa điểm bằng thuật toán Reciprocal Rank Fusion (RRF) ở cấp độ Document/Section. | • Vector câu hỏi truy vấn.<br>• Chuỗi văn bản câu hỏi.<br>• Chỉ mục BM25 và kho vector đã nạp trên RAM/Qdrant. | • Danh sách Top-K documents/sections ứng viên ban đầu kèm điểm số RRF và siêu dữ liệu. |
| **Module 4: Top-K Graph Search Engine** | **Pipeline Full Development:** Khởi tạo đồ thị con cục bộ từ Top-K documents; duyệt đồ thị có giới hạn (Bounded BFS/PPR) trên các bảng thực thể và quan hệ để kết nối văn bản - ảnh. | • Danh sách Top-K documents từ Module 3.<br>• Bảng tri thức: `kg_entities`, `kg_relations`, `visual_objects`, `evidence_alignments`. | • Đồ thị con bằng chứng (subgraph evidence) gồm các node thực thể, cạnh quan hệ và vùng ảnh liên quan. |
| **Module 5: Evidence Packager & VQA Engine** | Đóng gói toàn bộ bằng chứng văn bản (quote span) và thị giác (ảnh/bbox) thành cấu trúc `EvidencePacket JSON`; chuyển sang mô hình VLM để sinh câu trả lời hoặc từ chối (abstain). | • Đồ thị con bằng chứng từ Module 4 (hoặc kết quả phẳng từ Module 3).<br>• Câu hỏi và ảnh truy vấn của người dùng. | • Tệp `evidence_packet.json` chuẩn hóa.<br>• Câu trả lời VQA hoàn chỉnh kèm trích dẫn nguồn gốc xác thực. |
| **Module 6: Application UI & Replay Gate** | Giao diện web tương tác Streamlit hiển thị truy vấn, ảnh minh chứng, đồ thị con trực quan, câu trả lời VQA; đi kèm bộ kiểm thử toàn vẹn tự động (fail-closed). | • Thao tác người dùng (nhập câu hỏi, upload ảnh, điều chỉnh ngưỡng K, chọn baseline / full dev). | • Giao diện trực quan hóa kết quả tìm kiếm, đồ thị tri thức, câu trả lời và nút tải gói bằng chứng JSON. |

---

## PHẦN 3: ĐẶC TẢ CHUẨN CẤU TRÚC GÓI BẰNG CHỨNG (VQA EVIDENCE PACKET JSON)

Gói bằng chứng `EvidencePacket` là hợp đồng giao tiếp dữ liệu bắt buộc giữa bộ phận tìm kiếm/duyệt đồ thị và mô hình ngôn ngữ thị giác downstream:

```json
{
  "schema_version": "semeval-vqa-evidence-2.2",
  "query": {
    "query_id": "vqa_query_20261112_001",
    "question_text": "Cột cờ Hà Nội được xây dựng vào triều đại nào và cao bao nhiêu mét?",
    "query_image_sha256": "8a3f...d1e2"
  },
  "retrieved_documents": [
    {
      "doc_id": "d_cot_co_ha_noi_01",
      "source_revision": "75688039",
      "title": "Cột cờ Hà Nội",
      "rrf_rank": 1,
      "rrf_score": 0.0325
    }
  ],
  "graph_evidence": {
    "subgraph_nodes": [
      {"entity_id": "e_cot_co", "canonical_name": "Cột cờ Hà Nội", "type": "Monuments"},
      {"entity_id": "e_nha_nguyen", "canonical_name": "Nhà Nguyễn", "type": "Dynasty"},
      {"entity_id": "e_chieu_cao", "canonical_name": "33,4 m", "type": "Measurement"}
    ],
    "subgraph_triplets": [
      {"subject": "Cột cờ Hà Nội", "predicate": "xây_dựng_thời", "object": "Nhà Nguyễn", "evidence_quote": "được xây dựng từ năm 1805 đến năm 1812 dưới thời vua Gia Long triều Nguyễn"},
      {"subject": "Cột cờ Hà Nội", "predicate": "chiều_cao", "object": "33,4 m", "evidence_quote": "toàn bộ công trình có chiều cao 33,4 mét"}
    ]
  },
  "visual_evidence": [
    {
      "asset_id": "img_cot_co_main",
      "sha256": "b4c1...e99a",
      "bbox": [120, 45, 480, 600],
      "object_label": "Kỳ đài",
      "alignment_confidence": 0.94
    }
  ],
  "summary": {
    "top_confidence": 0.92,
    "has_sufficient_evidence": true,
    "abstain_recommended": false
  }
}
```

---

## PHẦN 4: DANH MỤC 13 FILE PYTHON CẦN CODE THEO MODULE

### MODULE 1: TIỀN XỬ LÝ DỮ LIỆU SEMEVAL & THỰC THỂ (`src/ds201_temporal_learning/preprocessing/`)

1. **`section_ingest.py` (Parser Section & Cấu trúc SemEval)**
   - **Chức năng:** Đọc dữ liệu canonical JSONL từ `semeval_crawl` v0.2.1, xác thực tính hợp lệ theo schema, chuẩn hóa văn bản tiếng Việt Unicode NFC, phân rã tài liệu thành các cây section, block bố cục, đơn vị văn bản trích xuất (`text_units`) và ánh xạ vị trí hình ảnh.
   - **Đầu vào:** Tệp canonical JSONL và thư mục hình ảnh gốc đã tải về.
   - **Đầu ra:** Dữ liệu có cấu trúc phục vụ xuất khẩu ra 6 bảng cơ sở dữ liệu.

2. **`load_semeval_db.py` (Trình Nạp Cơ Sở Dữ Liệu PostgreSQL semeval v2.2)**
   - **Chức năng:** Kết nối cơ sở dữ liệu PostgreSQL cục bộ, khởi tạo schema `semeval` theo DDL chuẩn, nạp đồng thời dữ liệu vào 6 bảng cấu trúc (`documents`, `document_sections`, `document_blocks`, `text_units`, `document_images`, `image_assets`) trong một transaction duy nhất, kiểm tra ràng buộc toàn vẹn khóa ngoại và tự động rollback khi phát hiện lỗi.
   - **Đầu vào:** Bundle dữ liệu trích xuất từ `section_ingest.py`.
   - **Đầu ra:** Cơ sở dữ liệu PostgreSQL `semeval` v2.2 sẵn sàng phục vụ truy vấn downstream.

3. **`entity_relation_extractor.py` (Trích Xuất Thực Thể & Quan Hệ Tri Thức)**
   - **Chức năng:** Quét các đoạn trích `text_units`, nhận diện thực thể văn hóa (địa danh, triều đại, hiện vật, lễ hội), liên kết các bí danh (alias) về thực thể chuẩn, bóc tách bộ ba quan hệ ngữ nghĩa `(subject, predicate, object)` kèm trích dẫn văn bản chính xác (`quote/span`) để nạp vào các bảng `kg_entities`, `kg_relations`, `kg_evidence`.
   - **Đầu vào:** Bảng `text_units` và bộ từ điển thực thể di sản văn hóa.
   - **Đầu ra:** Dữ liệu chuẩn nạp vào các bảng Knowledge Graph của SemEval.

4. **`visual_asset_aligner.py` (Khử Trùng Lặp Ảnh & Căn Chỉnh Đối Tượng Thị Giác)**
   - **Chức năng:** Tính toán mã băm SHA-256 trên toàn bộ kho ảnh để khử trùng lặp 1.044 ảnh trùng byte; liên kết các bounding box đối tượng nhận diện được (`visual_objects`) với các vị trí xuất hiện trong bài (`document_images`), thiết lập quan hệ căn chỉnh bằng chứng đa phương thức (`evidence_alignments`).
   - **Đầu vào:** Kho 28.505 ảnh gốc và nhãn nhận diện thị giác từ detector.
   - **Đầu ra:** Dữ liệu bảng `image_assets`, `visual_objects` và `evidence_alignments`.

5. **`vqa_dataset_curator.py` (Quản Lý Phân Tập Dữ Liệu VQA)**
   - **Chức năng:** Ghép nối bộ câu hỏi Viet-Cultural-VQA với ảnh và tài liệu; thực hiện phân tập train / validation / test theo nhóm thực thể và nguồn (group split) nhằm chống rò rỉ thông tin (leakage); chuẩn hóa danh sách câu trả lời chuẩn (gold answer aliases).
   - **Đầu vào:** Tệp chú thích VQA JSON và danh mục thực thể văn hóa.
   - **Đầu ra:** Các tập chỉ số phân chia dữ liệu `train_split.json`, `val_split.json`, `test_split.json`.

---

### MODULE 2: TRÍCH XUẤT ĐẶC TRƯNG ĐA PHƯƠNG THỨC & LẬP CHỈ MỤC (`src/ds201_temporal_learning/encoders/`)

6. **`text_encoder.py` (Mã Hóa Vector Ngữ Nghĩa Văn Bản & BM25)**
   - **Chức năng:** Trích xuất vector đặc trưng ngữ nghĩa dày đặc (Dense Vector 1024D) từ các đoạn trích `text_units` sử dụng mô hình nhúng BAAI/bge-m3; đồng thời tiền xử lý tách từ tiếng Việt để xây dựng cấu trúc chỉ mục đảo BM25 phục vụ truy vấn từ khóa nhanh.
   - **Đầu vào:** Danh sách chuỗi văn bản trích xuất từ bảng `text_units`.
   - **Đầu ra:** Ma trận vector nhúng float32 1024D và tệp chỉ mục từ vựng BM25.

7. **`visual_encoder.py` (Mã Hóa Đặc Trưng Hình Ảnh)**
   - **Chức năng:** Trích xuất vector đặc trưng thị giác từ toàn bộ kho ảnh `image_assets` duy nhất sử dụng mô hình Google SigLIP (768D) cho phiên bản mở rộng; tích hợp sẵn hàm tính toán HSV Color Histogram (512D) cho phiên bản baseline CPU; chuẩn hóa vector L2.
   - **Đầu vào:** Các tệp hình ảnh từ kho lưu trữ.
   - **Đầu ra:** Ma trận vector đặc trưng hình ảnh và tệp ánh xạ `asset_id`.

---

### MODULE 3: TRUY VẤN FLAT-HYBRID & XẾP HẠNG ỨNG VIÊN (`src/ds201_temporal_learning/retrieval/`)

8. **`flat_hybrid_search.py` (Công Cụ Tìm Kiếm Flat-Hybrid BM25 + Vector)**
   - **Chức năng:** Nhận truy vấn đa phương thức từ người dùng (văn bản câu hỏi và/hoặc ảnh câu hỏi), thực hiện truy vấn đồng thời trên nhánh BM25 và nhánh Vector Cosine; kết hợp danh sách xếp hạng ứng viên bằng thuật toán Reciprocal Rank Fusion (RRF); hỗ trợ cấu hình trọng số linh hoạt.
   - **Đầu vào:** Vector câu hỏi, chuỗi văn bản truy vấn, tham số $K$ và trọng số kênh.
   - **Đầu ra:** Danh sách ứng viên xếp hạng theo thứ tự độ tương đồng kết hợp.

9. **`document_ranker.py` (Hợp Nhất Thứ Hạng Cấp Độ Document/Section)**
   - **Chức năng:** Tổng hợp điểm số từ các khối văn bản (`text_units`) và hình ảnh (`document_images`) về cấp độ tài liệu cha (`doc_id`) và chương mục (`section_key`); chọn lọc ra chính xác Top-K documents tiềm năng nhất để chuyển giao sang khối duyệt đồ thị Phase 2.
   - **Đầu vào:** Kết quả truy xuất thô từ `flat_hybrid_search.py`.
   - **Đầu ra:** Danh sách Top-K tài liệu chuẩn tắc kèm ID và điểm số tin cậy.

---

### MODULE 4: DUYỆT ĐỒ THỊ TRI THỨC TRÊN TOP-K DOCUMENTS (`src/ds201_temporal_learning/graph/`)

10. **`topk_graph_search.py` (Duyệt Đồ Thị Con Đa Phương Thức mKG-RAG)**
    - **Chức năng:** Tiếp nhận danh sách Top-K documents từ Module 3, truy vấn cơ sở dữ liệu PostgreSQL để trích xuất toàn bộ các thực thể (`kg_entities`), quan hệ (`kg_relations`), trích dẫn (`kg_evidence`) và đối tượng thị giác (`visual_objects`) thuộc các tài liệu này; thực thi thuật toán duyệt đồ thị có giới hạn (Bounded BFS hoặc Personalized PageRank) bắt đầu từ các thực thể trong câu hỏi để tìm kiếm đường đi bằng chứng kết nối văn bản - hình ảnh.
    - **Đầu vào:** Danh sách Top-K `doc_id`, chuỗi câu hỏi và ảnh truy vấn.
    - **Đầu ra:** Đồ thị con bằng chứng (subgraph) chứa các node, cạnh quan hệ và vùng ảnh liên quan nhất.

---

### MODULE 5: ĐÓNG GÓI BẰNG CHỨNG & KHỐI VLM TRẢ LỜI VQA (`src/ds201_temporal_learning/evidence/` & `vqa/`)

11. **`evidence_packager.py` (Trình Đóng Gói Gói Bằng Chứng EvidencePacket)**
    - **Chức năng:** Gom toàn bộ kết quả văn bản trích dẫn (`quote_spans`), thông tin định vị hình ảnh (`asset_id`, bounding boxes) và các bộ ba thực thể từ đồ thị con thành cấu trúc JSON chuẩn hóa `EvidencePacket` tuân thủ schema `semeval-vqa-evidence-2.2`.
    - **Đầu vào:** Đồ thị con bằng chứng từ Module 4 (hoặc danh sách trích đoạn từ Module 3).
    - **Đầu ra:** Tệp dữ liệu `evidence_packet.json` chuẩn tắc.

12. **`vqa_inference_engine.py` (Khối Suy Luận Trả Lời VQA & Kiểm Định Chéo)**
    - **Chức năng:** Tiếp nhận gói `EvidencePacket` cùng ảnh và câu hỏi của người dùng, đóng gói thành prompt có cấu trúc cấp cho mô hình VLM / LLM; thực hiện suy luận câu trả lời tiếng Việt có căn cứ nguồn gốc; tính toán điểm số tự tin (confidence score) để kích hoạt cơ chế từ chối trả lời (abstain) khi bằng chứng không thỏa mãn ngưỡng an toàn.
    - **Đầu vào:** Tệp `evidence_packet.json`, câu hỏi và ảnh truy vấn.
    - **Đầu ra:** Chuỗi câu trả lời hoàn chỉnh kèm danh mục trích dẫn nguồn hoặc thông báo từ chối.

---

### MODULE 6: GIAO DIỆN NGƯỜI DÙNG & BỘ KIỂM THỬ TOÀN VẸN (`streamlit_app/` & `tests/`)

13. **`app.py` & `test_pipeline_integration.py` (Ứng Dụng Streamlit & Kiểm Thử)**
    - **`app.py`:** Ứng dụng web tương tác xây dựng bằng Streamlit cho phép người dùng nhập câu hỏi, tải ảnh truy vấn, lựa chọn chế độ xử lý (Baseline Flat-Hybrid hoặc Full Dev Top-K Graph Search), trực quan hóa Top-K hình ảnh, đồ thị con tri thức văn hóa, hiển thị câu trả lời VQA và cung cấp nút tải xuống gói bằng chứng JSON.
    - **`test_pipeline_integration.py`:** Bộ kiểm thử đơn vị và tích hợp tự động kiểm tra toàn vẹn luồng dữ liệu từ tiền xử lý, trích xuất vector, tìm kiếm RRF, duyệt đồ thị đến định dạng schema của Evidence Packet theo nguyên tắc fail-closed.
    - **Đầu vào:** Tương tác của người dùng và các ca kiểm thử giả lập (mock fixtures).
    - **Đầu ra:** Giao diện trực quan và báo cáo kiểm định chất lượng PASS/FAIL.

---

## PHẦN 5: XÁC ĐỊNH RANH GIỚI VÀ QUY CHẾ LÀM VIỆC CHUNG

1. **Workspace Cá Nhân (`DS201-Temporal-Retrieval-Learning`):**
   - Vị trí: `C:\Users\GF63\Documents\DS201-Temporal-Retrieval-Learning`
   - Phạm vi: Sở hữu toàn bộ Living Knowledge Vault (`Documents/`), mã nguồn chi tiết, bộ kiểm thử, pipeline scripts, tầng tổng hợp `Documenting/` và các checkpoint thực nghiệm.
   - Nguyên tắc: Không sao chép các tệp tạm, vault cá nhân hay thông tin bí mật sang kho lưu trữ nhóm.

2. **Workspace Cộng Tác Nhóm (`Course-Collaboration/DS201`):**
   - Vị trí: `C:\Users\GF63\Documents\Course-Collaboration\DS201` (đồng bộ remote `https://github.com/JH111334/DS201`).
   - Phạm vi: Chỉ chứa các tài liệu báo cáo kỹ thuật chính thức (PDF/DOCX), hồ sơ dữ liệu `DATA-CARD.md`, tiến độ `PROGRESS.md`, quyết định `DECISIONS.md`, sơ đồ `DS201-PIPELINE.pdf` và các khung thư mục đã quy ước.
   - Thẩm quyền: Thực hiện theo đúng `Documents/COLLABORATION.md` và `Documents/DECISIONS.md`.
