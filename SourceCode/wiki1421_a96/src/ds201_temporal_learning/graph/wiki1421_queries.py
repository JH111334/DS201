"""Trộn cùng một cache ảnh/chữ thành hai biểu diễn truy vấn Wiki1421."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class DualQueries:
    """Ma trận query–entity và query–relation trên cùng thứ tự câu."""

    entity: np.ndarray
    relation: np.ndarray


def fuse_queries(
    image: np.ndarray,
    text: np.ndarray,
    *,
    entity_image_weight: float,
    relation_image_weight: float,
) -> DualQueries:
    """Chuẩn hóa từng modality, sau đó trộn theo vai trò truy xuất."""
    import numpy as np

    if image.ndim != 2 or text.shape != image.shape or not image.size:
        raise ValueError("Hai ma trận ảnh và chữ phải cùng shape và có ít nhất một query")
    weights = (entity_image_weight, relation_image_weight)
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in weights):
        raise ValueError("Trọng số ảnh ngoài [0, 1]")

    def normalized(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 1e-8).any():
            raise ValueError("Query vector rỗng hoặc chứa giá trị không hữu hạn")
        return values / norms

    norm_image, norm_text = normalized(image), normalized(text)
    return DualQueries(*(normalized(w * norm_image + (1 - w) * norm_text) for w in weights))
