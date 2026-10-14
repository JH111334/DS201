# Viet Cultural VQA — Data card

Dữ liệu cho [truy xuất ảnh văn hóa Việt Nam](../Documents/TOPIC.md). Card ghi nguồn và việc đã kiểm; nhãn VQA chưa phải qrels truy xuất.

| Trường | Nội dung |
|---|---|
| Nguồn | [Dangindev/viet-cultural-vqa](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa/tree/cc8be7959e9667e9802053bc7f50677f70ea5730) |
| Ngày đối chiếu nguồn / kiểm byte | 13/10/2026 / 14/10/2026 |
| Revision | `cc8be7959e9667e9802053bc7f50677f70ea5730` |
| License | [Apache-2.0](LICENSE-APACHE-2.0.txt) do tác giả khai báo; [attribution](SOURCE-NOTICE.md). Chưa kiểm độc lập quyền từng ảnh |
| Kiểm kê Hub | 28.523 file; 28.505 ảnh; 12.920.176.643 byte |
| Payload mirror | 28.520 file; 28.505 ảnh; 12.920.147.074 byte; bỏ loader Python, README và .gitattributes |
| Đóng gói | [25 ZIP shard](BUNDLES.json) dưới 512 MiB/gói; tổng 12.924.980.008 byte |
| Integrity | Local checksum khớp nguồn; toàn bộ byte remote cả hai repo khớp SHA-256/size, 0 mismatch |
| Trùng ảnh chính xác | 27.461 SHA-256 khác nhau; 1.044 file ảnh trùng byte |
| Near-duplicate thị giác | NOT_RUN |
| Review | Codex kiểm nguồn và byte; người review nhãn chưa phân công |
| Vai trò | Gallery ảnh, annotations làm ngữ cảnh, cultural KB cho RAG; split VQA cần kiểm lại cho retrieval |
| Qrels / split retrieval | HOLD — cần review query–gallery và chia nhóm ảnh/thực thể/nguồn |
| Mirror | UPLOAD_VERIFIED — [receipt hai repo](MIRROR-RECEIPT.json) |
| Dọn payload local | BLOCKED — bản tạm ngoài repo chưa xóa; checkout chỉ giữ LFS pointers |

Dataset card và bảng split có số ảnh không khớp; dùng [manifest](SOURCE-MANIFEST.json) và [kiểm kê Hub](SOURCE-FILES.json.gz) tại revision đã pin. Số đếm và kiểm checksum không phải kết quả truy xuất.

ZIP giữ nguyên đường dẫn và byte ảnh/JSON; [checksum từng file](VERIFIED-FILES.json.gz) hỗ trợ đối chiếu khi giải nén. Giữ ảnh cùng SHA-256 trong cùng split; chưa kết luận corpus sạch near-duplicate. MIT của repo không áp dụng cho dữ liệu. Qrels/model/compute còn HOLD.

Scope 14/10: CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. Gallery/context/query chung; question-image-answer gold và Normalized EM/Token F1 chỉ DS201. QA val/test answers không vào index/graph; gold/normalization/evaluator HOLD. Cleanup retry BLOCKED, chưa xóa payload.
