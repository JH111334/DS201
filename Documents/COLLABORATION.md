# Làm việc chung cho CS406 và DS201

Hướng dẫn project chuẩn; đọc [đề tài và hợp đồng](../README.md#topic), [quyết định](DECISIONS.md), [data card](../data/DATA-CARD.md) và [tiến độ](PROGRESS.md) trước thay đổi. [Thành viên](../README.md#team) có đúng ba người.

## Phạm vi hiện hành

- DS201 là repo làm việc chung cho hai môn. CS406 dùng Flat VQA. DS201 dùng cùng nền tảng và thêm graph. [Bảng phân công](TEAM-TASK-PLAN.md) ghi đầu ra và các mốc của từng môn.
- README root gộp giới thiệu, đề tài, mục lục và thành viên. PDF DS201 ở root, giữ nguyên byte; không copy PDF môn kia. `Documents` chứa kỹ thuật, định hướng, decisions/states và notices; `Reference` chứa nguồn tham khảo bên ngoài.
- Nhánh `Khang` chứa [phần nền tảng đã bàn giao](Foundation/README.md) và kiểm thử offline. Giữ vault, lịch sử, thông tin xác thực và cấu hình máy trong workspace cá nhân. Dữ liệu, model và compute theo gate hiện hành.
- Metadata/dữ liệu cần quyền, revision/checksum và Git LFS. Giữ nguyên license, attribution, mirror receipts và trạng thái HOLD/UNKNOWN; không sửa dữ liệu để làm đẹp cấu trúc.
- Root không chứa AGENTS; dùng global host pointer đến file này và README. Quy tắc bỏ AGENTS chỉ áp dụng repo chung, không workspace cá nhân.

## Cộng tác và xuất bản

Đặt issue, trao đổi kỹ thuật và PR của cả hai môn tại DS201. Mỗi issue có người phụ trách, đầu ra và người review. Ghi `[Chung]`, `[CS406]` hoặc `[DS201]` ở tiêu đề. Đọc [cách đóng góp](../.github/CONTRIBUTING.md).

Viết tiếng Việt có dấu, gọn, có nguồn; không nâng evidence class từ scaffold. Writing style không hạn chế format, màu, font, layout hoặc graphics. PDF gốc được bảo toàn, không render lại trong đợt sắp xếp này.

Bắt đầu branch từ `main` của DS201. Gắn PR với issue rồi review trước khi merge. Mỗi thay đổi dùng chung vào DS201 một lần. Khi sử dụng đầu ra cho CS406, dẫn đúng commit DS201 trong báo cáo hoặc bài nộp. [Repo CS406 trước đây](https://github.com/JH111334/CS406) là nguồn tra cứu cho module còn cần chuyển. Kiểm liên kết, license và LFS theo phạm vi thay đổi.
