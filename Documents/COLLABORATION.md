# Cộng tác trong DS201

[Đề tài và thành viên](../README.md) · [Quyết định](DECISIONS.md) · [Hồ sơ dữ liệu](../data/DATA-CARD.md) · [Tiến độ](PROGRESS.md)

## Phạm vi bàn giao

Tách đầu ra truy xuất khỏi đáp án VQA. Khi điều chỉnh cách chọn đoạn, giữ được liên kết đến bài, phiên bản và đơn vị nguồn. Khi thay bộ sinh, ghi rõ trọng số khởi tạo, mẫu học, chỉ dẫn và giải mã. [Kiến trúc](ARCHITECTURE.md) và [giao thức đánh giá](EXPERIMENTS.md) là căn cứ để đối chiếu các thay đổi.

- [Nền tảng](Foundation/README.md) và biên nhận Wiki40 giữ phạm vi lịch sử. B1–B3 ở lượt kiểm thử dùng quy ước trong [bảng trạng thái](PIPELINE-STATUS.md).
- Thay đổi phương pháp hoặc dữ liệu cần ghi lý do, ảnh hưởng tới phép so sánh và đầu ra có thể kiểm tra. Bảo toàn biên nhận gốc. Phân biệt kết quả phát lại trên CPU với kết quả huấn luyện hoặc suy luận mới.
- Dữ liệu chia sẻ cần quyền, phiên bản và mã băm. Giữ thông tin xác thực, đường dẫn cá nhân và bộ nhớ đệm ngoài kho. Xem [giấy phép và nguồn](THIRD_PARTY_NOTICES.md).

## Quy trình

Theo [hướng dẫn đóng góp](../.github/CONTRIBUTING.md), xác định đầu ra, người phụ trách và người rà soát trên issue. Bàn giao thay đổi trên nhánh `Khang` qua pull request. Đối chiếu kiểm thử, liên kết, quyền dữ liệu và tính nhất quán của [bảng kết quả](../results/README.md) trước khi nhập vào `main`.
