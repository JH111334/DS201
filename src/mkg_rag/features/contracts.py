"""Định nghĩa interface local cho encoder chưa triển khai."""

from typing import Protocol


class LocalEncoder(Protocol):
    """Giữ interface representation; chưa gắn model hoặc provider."""

    def encode(self, text: str, image_id: str) -> tuple[float, ...]:
        """Trả vector từ artifact local có revision khi model gate mở."""
        ...
