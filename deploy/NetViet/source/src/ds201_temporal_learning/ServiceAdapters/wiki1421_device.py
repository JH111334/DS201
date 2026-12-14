"""Xác nhận đúng GPU của lượt Stage 2 trước khi nạp model."""

from __future__ import annotations

import re
from typing import Any

_RTX_PRO_6000 = re.compile(r"\bRTX\s+PRO\s+6000\b", re.IGNORECASE)


def is_rtx_pro_6000(name: object) -> bool:
    """Nhận đúng SKU RTX PRO 6000 từ tên thiết bị runtime."""
    return isinstance(name, str) and _RTX_PRO_6000.search(name) is not None


def require_rtx_pro_6000(runtime: Any = None) -> str:
    """Xác minh thiết bị cuda:0 mà cả hai backend thực sự sử dụng."""
    if runtime is None:
        import torch

        runtime = torch
    if not runtime.cuda.is_available():
        raise ValueError("Cần RTX PRO 6000 trên cuda:0, runtime chưa có CUDA")
    name = runtime.cuda.get_device_name(0)
    if not is_rtx_pro_6000(name):
        raise ValueError(f"Cần RTX PRO 6000 trên cuda:0, nhận {name}")
    return name
