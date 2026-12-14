"""Adapter xuất hai thành phần từ Jina query worker native đã ghim."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any


def component_worker(native_source: str) -> str:
    """Giữ pipeline encode gốc và xuất ma trận ảnh/chữ theo từng query."""
    tree = ast.parse(native_source)
    (main,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    anchors = [
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == ["fused_q"]
    ]
    if len(anchors) != 1 or not all(
        name in native_source for name in ("qt_emb", "ui_emb", "q_img_idx")
    ):
        raise ValueError("Không thấy biên modality của Jina worker đã ghim")
    main.body[anchors[0] :] = ast.parse(
        """out = Path(job["components_out"])
out.mkdir(parents=True, exist_ok=False)
np.save(out / "text.npy", qt_emb, allow_pickle=False)
np.save(out / "image.npy", ui_emb[q_img_idx], allow_pickle=False)
"""
    ).body
    return ast.unparse(tree) + "\n"


def native_query_job(queries: Sequence[dict[str, Any]], query_texts: Sequence[str]) -> dict:
    """Gộp ảnh theo SHA và giữ thứ tự hàng của H1."""
    if len(queries) != len(query_texts) or not queries:
        raise ValueError("Thiếu modality tương ứng với query")
    index_by_sha: dict[str, int] = {}
    paths: list[str] = []
    indices: list[int] = []
    for q in queries:
        digest = q["image_sha256"]
        if digest not in index_by_sha:
            index_by_sha[digest] = len(paths)
            paths.append(q["image_path"])
        indices.append(index_by_sha[digest])
    return {
        "query_texts": list(query_texts),
        "unique_image_paths": paths,
        "query_to_unique_idx": indices,
        "query_is_generic": [False] * len(queries),
        "alpha": 0.7,
    }
