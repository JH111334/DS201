# Làm việc chung — DS201

Hướng dẫn project chuẩn; đọc [đề tài và hợp đồng](../README.md#topic), [quyết định](DECISIONS.md), [data card](../data/DATA-CARD.md) và [tiến độ](PROGRESS.md) trước thay đổi. [Thành viên](../README.md#team) có đúng ba người.

## Phạm vi hiện hành

- DS201: truy xuất ảnh và trả lời VQA với gold/evaluator riêng. Basic RAG baseline trước mKG-RAG; thiết kế chưa là implementation hoặc metric thực nghiệm. Repo [CS406](https://github.com/JH111334/CS406) tách riêng.
- README root gộp giới thiệu, đề tài, mục lục và thành viên. PDF DS201 ở root, giữ nguyên byte; không copy PDF môn kia. `Documents` chứa kỹ thuật, định hướng, decisions/states và notices; `Reference` chứa nguồn tham khảo bên ngoài.
- Theo chỉ thị mới, cho phép khung thư mục dự kiến với `.gitkeep` như [README](../README.md#documents). Chưa thêm source thực thi, tests/scripts/config chạy, CI, packages, services, API keys hoặc model; implementation/compute vẫn HOLD. Không nhập personal vault, Documenting hoặc history máy.
- Metadata/dữ liệu cần quyền, revision/checksum và Git LFS. Giữ nguyên license, attribution, mirror receipts và trạng thái HOLD/UNKNOWN; không sửa dữ liệu để làm đẹp cấu trúc.
- Root không chứa AGENTS; dùng global host pointer đến file này và README. Quy tắc bỏ AGENTS chỉ áp dụng repo chung, không workspace cá nhân.

## Cộng tác và xuất bản

Mỗi issue có người phụ trách, đầu ra và người review; không tự gán nhiệm vụ. Dùng branch/PR cho thay đổi chung. Đồng bộ quyết định dữ liệu/protocol khi phù hợp, không gộp metric hoặc pipeline hai môn. Đọc [cách đóng góp](../.github/CONTRIBUTING.md).

Viết tiếng Việt có dấu, gọn, có nguồn; không nâng evidence class từ scaffold. Writing style không hạn chế format, màu, font, layout hoặc graphics. PDF gốc được bảo toàn, không render lại trong đợt sắp xếp này.

Commit/push chỉ theo chỉ thị rõ ràng. Đợt layout hiện tại được người dùng yêu cầu push `origin/main`, commit message đúng `DS201`. Giữ pre-push/LFS/link gates; ngoại lệ root chỉ dành đúng PDF đã được chỉ định.
