# Viet Cultural VQA — Data card

Dữ liệu cho [truy xuất ảnh văn hóa Việt Nam](../Documents/TOPIC.md). Card ghi nguồn và giới hạn sử dụng; nhãn VQA chưa phải qrels truy xuất.

| Trường | Nội dung |
|---|---|
| Nguồn | [Dangindev/viet-cultural-vqa](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa/tree/cc8be7959e9667e9802053bc7f50677f70ea5730) |
| Ngày đối chiếu nguồn / cập nhật chuyển dữ liệu | 13/10/2026 / 14/10/2026 |
| Revision | `cc8be7959e9667e9802053bc7f50677f70ea5730` |
| License | Apache-2.0 do tác giả khai báo; chia sẻ có ghi nguồn. Chưa kiểm độc lập quyền từng ảnh |
| Kiểm kê từ Hub | 28.523 file, gồm 28.505 ảnh trong `images/`; 12.920.176.643 byte (12,03 GiB) |
| File lớn nhất | 278.915.088 byte |
| Checksum nguồn | [Manifest](SOURCE-MANIFEST.json) và [kiểm kê file](SOURCE-FILES.json.gz) có Git blob ID/LFS SHA-256 từ Hub |
| Raw integrity | NOT_YET_FULLY_VERIFIED — đang tải và đối chiếu checksum |
| Review | Codex đối chiếu card/API; người review nhãn chưa phân công |
| Vai trò | Ảnh làm gallery; annotations làm ngữ cảnh; cultural KB cho RAG. Split VQA cần kiểm lại cho retrieval |
| Qrels / split retrieval | HOLD — cần review query–gallery, nhóm thực thể/nguồn và near-duplicate |
| Dung lượng Git LFS | USER_CONFIRMED_AVAILABLE — người dùng xác nhận đủ dung lượng trả phí cho hai repo |
| Chuyển payload | TRANSFER_IN_PROGRESS — chưa upload và kiểm đủ hai remote |

Dataset card và bảng split có số ảnh không khớp; dùng kiểm kê tại revision đã pin. Số đếm nguồn không phải kết quả nhóm.

Một bản nguồn khoảng 12,03 GiB; hai repo tối đa khoảng 24,07 GiB trước đóng gói. Payload sẽ dùng ZIP shard tối đa 512 MiB, giữ đường dẫn và byte nguồn; bỏ Python loader, README và .gitattributes. Dung lượng LFS được xác nhận bởi người dùng, chưa có readback billing độc lập. MIT của repo chỉ áp dụng phần nhóm viết; dữ liệu giữ Apache-2.0 và attribution.
