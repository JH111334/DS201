# Quy trình cộng tác

Đọc [Documents chung](Documents/README.md). Tạo branch ngắn, sửa theo issue, mở PR có trigger/thay đổi/validation và reviewer khác tác giả. Mỗi PR cập nhật tiến độ và decision khi đổi contract. Không commit data/model/keys hoặc cấu hình máy. Core thay đổi cần replay cùng contract ở cả hai repo.

Kiểm tra trước commit: `PYTHONPATH=src python -m unittest discover -s tests -v`, `python scripts/validate_project.py`, `python scripts/run_fixture.py`. Với PowerShell: `$env:PYTHONPATH='src'`. Evidence fixture không phải benchmark.
