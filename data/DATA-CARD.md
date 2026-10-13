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
| Raw integrity | LOCAL_BYTES_VERIFIED — [checksum từng file](VERIFIED-FILES.json.gz) khớp nguồn, 0 mismatch |
| Trùng ảnh chính xác | 27.461 SHA-256 khác nhau; 1.044 file ảnh trùng byte |
| Near-duplicate thị giác | NOT_RUN |
| Review | Codex kiểm nguồn và byte; người review nhãn chưa phân công |
| Vai trò | Gallery ảnh, annotations làm ngữ cảnh, cultural KB cho RAG; split VQA cần kiểm lại cho retrieval |
| Qrels / split retrieval | HOLD — cần review query–gallery và chia nhóm ảnh/thực thể/nguồn |
| Dung lượng Git LFS | USER_CONFIRMED_AVAILABLE cho cả hai repo |
| Chuyển payload | LOCAL_BYTES_VERIFIED_UPLOAD_PENDING — remote/readback PENDING |

Dataset card và bảng split có số ảnh không khớp; dùng [manifest](SOURCE-MANIFEST.json) và [kiểm kê Hub](SOURCE-FILES.json.gz) tại revision đã pin. Số đếm nguồn và kiểm checksum không phải kết quả truy xuất.

ZIP giữ nguyên đường dẫn và byte ảnh/JSON. Nhóm giữ ảnh cùng SHA-256 trong cùng split; chưa kết luận corpus sạch near-duplicate. MIT của repo không áp dụng cho dữ liệu. Chỉ xóa payload local sau khi xác minh cả hai remote; model/compute chưa mở.
