# Dữ liệu

Nguồn đã chọn: [Viet Cultural VQA](DATA-CARD.md), dùng cho gallery ảnh văn hóa và ngữ cảnh của Basic RAG, sau đó mKG-RAG. [Manifest](SOURCE-MANIFEST.json) pin revision; [kiểm kê file](SOURCE-FILES.json.gz) giữ size và checksum do Hub cung cấp.

Người dùng đã xác nhận dung lượng Git LFS trả phí đủ cho cả hai repo. Payload đang chuyển tại revision đã pin; chưa kiểm đủ byte local hay xác minh hai remote.

Dữ liệu sẽ đóng thành ZIP shard tối đa 512 MiB, giữ đường dẫn và byte ảnh/JSON nguồn. Không mirror Python loader, README hay .gitattributes của nguồn. BUNDLES.json và VERIFIED-FILES.json.gz sẽ ghi archive và kết quả kiểm checksum; SOURCE-NOTICE.md và license dữ liệu giữ attribution. Chỉ xóa payload local sau khi kiểm đủ hai remote.

Nhãn VQA hỗ trợ tạo query; qrels và split retrieval còn HOLD. Preprocessing fit trên train; validation/test dành cho đánh giá. Xem [vai trò dữ liệu](../Documents/DATA.md).
