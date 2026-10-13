"""Chuẩn hóa lexical baseline; không fit vocabulary trên test."""

import re


def tokens(text: str) -> set[str]:
    """Trả token Unicode dùng cho fixture lexical scoring."""
    return set(re.findall(r"\w+", text.casefold()))
