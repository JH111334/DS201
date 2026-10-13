"""Định nghĩa query, document và evidence với provenance tối thiểu."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def require_text(*values: str) -> None:
    """Chặn identifier hoặc nội dung rỗng."""
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Identifier và nội dung phải là chuỗi không rỗng")


@dataclass(frozen=True)
class Query:
    """Giữ ảnh truy vấn bằng ID và câu hỏi; không đọc ảnh từ mạng."""

    query_id: str
    image_id: str
    question: str

    def __post_init__(self) -> None:
        """Kiểm tra input contract."""
        require_text(self.query_id, self.image_id, self.question)


@dataclass(frozen=True)
class Document:
    """Giữ nội dung document và group để kiểm leakage."""

    document_id: str
    text: str
    source_uri: str
    group_id: str

    def __post_init__(self) -> None:
        """Chặn document thiếu provenance."""
        require_text(self.document_id, self.text, self.source_uri, self.group_id)


@dataclass(frozen=True)
class Evidence:
    """Giữ node/region fixture, document gốc và liên kết trong graph."""

    evidence_id: str
    document_id: str
    text: str
    source_uri: str
    modality: str = "text"
    bbox: tuple[float, float, float, float] | None = None
    neighbors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Kiểm modality và bounding box chuẩn hóa."""
        require_text(self.evidence_id, self.document_id, self.text, self.source_uri)
        if self.modality not in {"text", "visual", "multimodal"}:
            raise ValueError("Modality không hợp lệ")
        if self.modality != "text" and self.bbox is None:
            raise ValueError("Visual evidence cần bbox")
        if self.bbox is not None:
            if len(self.bbox) != 4 or any(type(x) not in {int, float} or not isfinite(x) for x in self.bbox):
                raise ValueError("Bbox phải có bốn tọa độ hữu hạn")
            x0, y0, x1, y1 = self.bbox
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("Bbox nằm ngoài ảnh hoặc có diện tích không dương")
