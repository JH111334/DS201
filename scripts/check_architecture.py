"""Kiểm tra chiều phụ thuộc Python từ mã nguồn, không nạp mô hình hoặc dữ liệu."""
from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Iterator
from fnmatch import fnmatchcase
from importlib.util import resolve_name
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "Documents/arch-layers.json"


class Layer(TypedDict, total=False):
    """Một tầng được xác định bằng tên mô-đun hoặc mẫu đường dẫn chấm."""

    name: str
    rank: int
    modules: list[str]
    globs: list[str]


class Contract(TypedDict):
    """Các thư mục tìm kiếm bổ sung chỉ áp dụng cho gói được chỉ định."""

    layers: list[Layer]
    include_lazy_imports: bool
    script_import_root: str
    import_roots: dict[str, list[str]]


def rank(name: str, layers: list[Layer]) -> int:
    """Mỗi mô-đun phải thuộc đúng một tầng, kể cả khi thêm tệp mới."""
    matches = [
        layer for layer in layers
        if name in layer.get("modules", [])
        or any(fnmatchcase(name, pattern) for pattern in layer.get("globs", []))
    ]
    if len(matches) != 1:
        raise ValueError(f"{name} thuộc {len(matches)} tầng")
    return matches[0]["rank"]


def inventory(root: Path) -> dict[str, Path]:
    """Duyệt cả các gói thực nghiệm lồng nhau và quy đổi __init__ về tên gói."""
    paths: dict[str, Path] = {}
    for folder in ("SourceCode", "scripts", "notebooks", "tests"):
        for path in sorted((root / folder).rglob("*.py")):
            parts = path.relative_to(root).with_suffix("").parts
            if any(part.startswith(".") or part == "__pycache__" for part in parts):
                continue
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            if name in paths:
                raise ValueError(f"Trùng mô-đun {name}")
            paths[name] = path
    return paths


def imports(path: Path, package: str) -> Iterator[tuple[int, str]]:
    """Đọc cả import tương đối, import trong hàm và nhánh dự phòng."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            if node.module:
                yield node.lineno, base
            for alias in node.names:
                yield node.lineno, f"{base}.{alias.name}"


def search_order(source: str, package: str, contract: Contract) -> list[str]:
    """Ưu tiên gốc của bản chạy tương ứng khi nhiều gói có cùng tên."""
    groups = contract["import_roots"]
    matches = [key for key in groups if fnmatchcase(source, key)]
    scoped = groups[max(matches, key=len)] if matches else []
    return [package, *scoped, "", contract["script_import_root"]]


def check(root: Path, contract: Contract) -> tuple[int, int]:
    """Đếm cạnh nội bộ, dừng khi có import ngược tầng hoặc đồ thị rỗng."""
    layers = contract["layers"]
    if not contract["include_lazy_imports"] or contract.get("allowlisted_legacy_edges"):
        raise ValueError("Cần kiểm tra mọi import, kể cả trong hàm")
    if [layer["rank"] for layer in layers] != list(range(len(layers))):
        raise ValueError("Thứ tự các tầng phải liên tiếp từ 0")
    paths = inventory(root)
    ranks = {name: rank(name, layers) for name in paths}
    edges: set[tuple[str, str]] = set()
    for name, path in paths.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        roots = search_order(name, package, contract)
        for line, target in imports(path, package):
            for prefix in roots:
                candidate = f"{prefix}.{target}" if prefix else target
                if candidate not in ranks:
                    continue
                if ranks[candidate] > ranks[name]:
                    raise ValueError(f"{path.relative_to(root)}:{line} · {name} -> {candidate}")
                if candidate != name:
                    edges.add((name, candidate))
                break
    if not edges:
        raise ValueError("Không tìm thấy phụ thuộc nội bộ")
    return len(paths), len(edges)


def main() -> None:
    """Đọc bản công bố, chỉ đồng bộ bản cục bộ khi có yêu cầu."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Đồng bộ cấu hình arch-check cục bộ")
    args = parser.parse_args()
    content = CONTRACT.read_bytes()
    modules, edges = check(ROOT, json.loads(content))
    if args.install:
        target = ROOT / ".agents" / CONTRACT.name
        if target.parent.is_symlink() or target.is_symlink():
            raise ValueError("Đích cấu hình là liên kết tượng trưng")
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(content)
    print(f"{modules} mô-đun, {edges} cặp phụ thuộc nội bộ")


if __name__ == "__main__":
    main()
