# Dữ liệu

[Viet Cultural VQA](DATA-CARD.md) cung cấp gallery ảnh văn hóa và ngữ cảnh cho Basic RAG, sau đó mKG-RAG. [Manifest nguồn](SOURCE-MANIFEST.json) pin revision; [kiểm kê Hub](SOURCE-FILES.json.gz) và [checksum đã kiểm](VERIFIED-FILES.json.gz) giữ provenance.

Payload local đã kiểm đủ checksum: 28.520 file, gồm 28.505 ảnh; 0 mismatch. Có [25 ZIP shard](BUNDLES.json), mỗi gói dưới 512 MiB, giữ đường dẫn và byte nguồn. Tải đủ các gói rồi giải nén vào cùng thư mục gốc để khôi phục cấu trúc ảnh, annotations, cultural_kb và splits. Không có Python loader nguồn.

Trạng thái: LOCAL_BYTES_VERIFIED_UPLOAD_PENDING. Dung lượng Git LFS do người dùng xác nhận đủ cho hai repo; upload và readback remote còn PENDING. Chỉ xóa payload local sau khi kiểm đủ hai remote.

[License Apache-2.0](LICENSE-APACHE-2.0.txt) và [nguồn dữ liệu](SOURCE-NOTICE.md) áp dụng cho payload. Có 1.044 file ảnh trùng SHA-256; giữ cùng nhóm checksum khi chia tập. Near-duplicate thị giác, qrels và split retrieval còn cần review. Xem [vai trò dữ liệu](../Documents/DATA.md).
