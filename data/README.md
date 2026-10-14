# Dữ liệu

[Viet Cultural VQA](DATA-CARD.md) cung cấp gallery ảnh văn hóa và ngữ cảnh cho Basic RAG, sau đó mKG-RAG. [Manifest nguồn](SOURCE-MANIFEST.json), [kiểm kê Hub](SOURCE-FILES.json.gz) và [checksum từng file](VERIFIED-FILES.json.gz) giữ provenance.

Payload gồm 28.520 file, có 28.505 ảnh, đóng thành [25 ZIP shard](BUNDLES.json) dưới 512 MiB/gói. Cả hai repo đã upload và kiểm toàn bộ byte remote bằng SHA-256/size, 0 mismatch; xem [receipt mirror](MIRROR-RECEIPT.json).

Dùng Git LFS để tải đủ gói rồi giải nén vào cùng thư mục gốc. ZIP giữ đường dẫn và byte ảnh/JSON; không có Python loader nguồn. Checkout hiện chỉ giữ LFS pointers. Bản dữ liệu tạm ngoài repo chưa xóa; cleanup BLOCKED.

[Apache-2.0](LICENSE-APACHE-2.0.txt) và [attribution](SOURCE-NOTICE.md) áp dụng cho payload. Có 1.044 file ảnh trùng SHA-256; giữ cùng nhóm checksum khi chia tập. Near-duplicate thị giác, qrels và split retrieval còn cần review. Xem [vai trò dữ liệu](../Documents/DATA.md).

CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. QA labels không thay retrieval qrels; QA val/test answers không index. [Pipeline](../Documents/ARCHITECTURE.md) và [metrics](../Documents/EXPERIMENTS.md) tách theo môn.
