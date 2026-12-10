# Chuẩn bị RAG-aware LoRA

## Giữ đối chứng

G1 Closed là adapter cha. Giữ Wiki1421, H1 D2, shortlist, Jina, A2 và scorer. K=1 dùng cho so sánh Dev hiện hành. B64 dành cho kiểm cổng, Confirm96 dành cho xác nhận. Chọn prompt bằng cohort Dev dành riêng trước khi khóa release. [Bảng Dev A96](RESULTS.md).

## Dữ liệu cần trước khi train

1. Xuất H1 có receipt cho `TRAIN_ELIGIBLE` và giữ danh sách nhóm ảnh cùng lịch sử tiếp xúc. Giữ câu hỏi, shortlist và evidence Train tách khỏi gold Dev/Test.
2. Tạo ứng viên qrels trên pool đã ghim, sau đó duyệt câu, đoạn, span và trạng thái đủ bằng chứng. Nhãn xuất hiện từ khóa chỉ dùng để lấy mẫu. Người duyệt xem đầu vào thực tế, kể cả trường hợp evidence rỗng và ca Graph đổi entity hoặc quote.
3. Render bằng tokenizer G1, kiểm lại span hỗ trợ sau giới hạn token. Chuẩn bị bốn nhóm Empty, Supporting, Mixed và Noisy. Tỷ lệ khởi điểm 20/30/35/15 đến từ thiết kế hiện hành. Nhóm Mixed cần ít nhất hai đoạn để có cả hỗ trợ và nhiễu. Tách giới hạn đoạn Train dự kiến bằng 2 khỏi K suy luận bằng 1.
4. Chốt mixture và biên nhận human review, kiểm phân phối biến thể và số bước optimizer thực tế. Mốc tối đa dự kiến 3.200 hàng, batch hiệu dụng 16, 200 bước, learning rate 2e-5 và BF16. Đặt loss trên token đáp án và giữ G1 làm đối chứng cố định.

## Phép kiểm trước khi mở lượt train

Dùng các ca đã duyệt để đo G1 với Closed, evidence truy xuất và evidence chắc chắn hỗ trợ. Nếu chèn đoạn hỗ trợ làm G1 phục hồi, kiểm coverage và ranking của retriever. Nếu G1 dùng sai đoạn hỗ trợ hoặc bị nhiễu làm mất câu đúng, dùng các ca đã xác minh đó để định hình mixture Train. Trước xác nhận độc lập, dựa vào hiệu ứng sử dụng evidence so với G1 và kiểm mức giữ điểm Closed. [Sufficient Context](https://openreview.net/forum?id=Jjr2Odj8DJ) · [ICLR 2024 về context nhiễu](https://openreview.net/forum?id=ZS4m74kZpH).

Trạng thái hiện tại là chuẩn bị CPU. Evidence Train, qrels đã duyệt, trace render và release của lượt continuation vẫn cần hoàn tất.
