# B2 · Trạng thái embedding và indexing

**Hoàn tất nhập cache, dựng index offline và kiểm replay** từ `embedding_data-20261205T190830Z-1-001.zip`. Luồng này đọc trực tiếp ZIP của Minh và catalog Wiki40. [Biên nhận kiểm định đã lọc](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/blob/794c8fbf79cd17049a62c5723590721ad635ca75/Documents/References/B2-EMBEDDING-INDEX-RECEIPT.json)

## Kết quả theo phạm vi

| Phạm vi | Ảnh | Văn bản | Trạng thái |
|---|---|---|---|
| Wiki40 | **475 ảnh × 768 chiều** từ 496 occurrence. Thứ tự index bám gallery canonical. | **2.029 vector × 1.024 chiều** của chunk dẫn xuất, nối qua span và block nguồn tới **5.340/5.629** chunk canonical. | **Đạt replay B2.** Section thiếu vector phù hợp dùng thứ tự chunk canonical theo cấu hình hiện có. |
| Full · 1.421 bài | **4.254 ảnh × 768 chiều** từ 5.049 occurrence. Ghi riêng **115 asset** được kê trong ZIP nhưng thiếu vector. | **15.006 vector × 1.024 chiều**. Kiểm ID, revision, section và span của toàn bộ hàng. | **Index staging.** Cần manifest gallery full, quyền ảnh và đối soát 115 asset trước khi xét phục vụ. |

Kiểm toàn bộ ma trận về `float32`, giá trị hữu hạn, chuẩn L2, thứ tự và khóa nguồn. Các vector cùng asset khớp trong sai số cho phép. Dựng lại index cho cùng SHA-256 từng file. Replay Wiki40 tại K=5, 10, 15 và 20 cho `candidates.jsonl` khớp byte với cache pilot trước đó. Các ca sai SHA gói, ma trận bị sửa và nạp nhầm full-staging đều dừng trước khi xuất ứng viên. **59 test đạt ở workspace tích hợp.** Checkout phát hành kiểm lại hai index, replay và cả 9 test.

## Luồng sử dụng

Chạy từ [checkout mã B2 đã ghim](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/tree/794c8fbf79cd17049a62c5723590721ad635ca75). Dùng đúng ZIP đã ghim trong lệnh. [Kho khôi phục ZIP](https://drive.google.com/drive/folders/1ecHKB6WIMEWyb1SvcpNYqfEUMEB3cia3)

1. [CLI B2](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/blob/794c8fbf79cd17049a62c5723590721ad635ca75/scripts/run_b2_retrieval.py) nhận ZIP embedding và SHA-256 đã chốt.
2. [Bộ nhập cache](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/blob/794c8fbf79cd17049a62c5723590721ad635ca75/src/ds201_temporal_learning/retrieval/b2_handoff.py) đối chiếu vector với row map, asset, occurrence, document, section và chunk.
3. [Module index](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/blob/794c8fbf79cd17049a62c5723590721ad635ca75/src/ds201_temporal_learning/retrieval/b2_index.py) chiếu vector chữ về canonical block. Index Wiki40 lưu ma trận, row IDs, ánh xạ chunk và manifest. Full-staging lưu riêng ma trận, row IDs và danh sách ảnh thiếu vector.
4. `replay-index` đọc lại manifest/ma trận Wiki40, chạy đúng retriever B2 và xuất ứng viên theo schema hiện hành.

```powershell
$env:PYTHONPATH = 'src'
$zip = 'embedding_data-20261205T190830Z-1-001.zip'
$pin = 'fe52cc2a0b7886b0314a5f8b50f3c735e6ef625d2510f92943c562f78eceaef5'
py -3.12 -B scripts/run_b2_retrieval.py import-embeddings --corpus Wiki40_B2_RAG.zip --embedding-zip $zip --embedding-sha256 $pin --index-dir artifacts/b2-embeddings/rebuild --json-out artifacts/b2-embeddings/rebuild.json
py -3.12 -B scripts/run_b2_retrieval.py replay-index --corpus Wiki40_B2_RAG.zip --index-dir artifacts/b2-embeddings/rebuild/wiki40 --json-out artifacts/b2-embeddings/replay.json --candidates-out artifacts/b2-embeddings/candidates.jsonl
```

## Dấu nhận dạng SHA-256

| Artifact | Tiền tố SHA-256 |
|---|---|
| Manifest index Wiki40 | `dc0cc4b013bd` |
| Manifest index full-staging | `975970ab48e5` |
| Ứng viên replay Wiki40 | `e51b1fb77c38` |

## Tiến độ và bước kế tiếp

- **Cache và index offline đã nghiệm thu.** SigLIP trong cache có revision trên row map. Tài liệu producer mô tả BGE-M3 dùng `embedding_text`, CLS pooling và chuẩn L2. Cần witness lần chạy có revision, tokenizer và tham số thực tế để xác nhận encoder mới khớp cache.
- **Truy vấn ảnh mới còn chờ canary.** Gói không kèm vector query từ pixel ngoài gallery. Bước nghiệm thu online là lấy một ảnh validation, encode bằng checkpoint/processor tương ứng, rồi đối chiếu vector và ứng viên với index. Tầng inference giữ trạng thái hiện hành. [Hợp đồng B2](B2-WIKI40.md)
- **115 asset full-staging** đã tìm đủ byte khớp SHA trên Drive. Trong đó 106 là ảnh tham chiếu ngoài DOM bài đích và 9 có membership Wiki40 nhưng thiếu occurrence trong DOM. Tất cả vẫn thiếu hàng SigLIP trong cache đã ghim. Chờ quyết định theo từng asset về occurrence, quyền và phạm vi giữ/loại trước khi dựng lại full. SHA-256 của bảng đối soát nội bộ là `38b20a9b3c4ae284c0372a9b668579e213e115e099c899fc074b94d1c2e6b8d7`.

[Tiến độ thống nhất](PROGRESS.md) · [Trạng thái từng luồng](PIPELINE-STATUS.md) · [Mã nguồn và biên nhận phát hành](https://github.com/JH111334/DS201-Temporal-Retrieval-Learning/tree/794c8fbf79cd17049a62c5723590721ad635ca75)
