"""Tạo bảng SHA ảnh A2 từ dữ liệu đã gắn sẵn, giữ nguyên nguồn và split."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_path(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("images",):
        raise ValueError(f"Đường dẫn ảnh ngoài contract A2: {relative}")
    full = root.joinpath(*path.parts).resolve(strict=True)
    if not full.is_relative_to(root) or not full.is_file():
        raise ValueError(f"Đường dẫn ảnh ngoài dataset hoặc ảnh thiếu: {relative}")
    return full


def build_lineage(
    queries: dict[str, dict[str, Any]],
    memberships: dict[str, list[str]],
    digest_for: Callable[[str], str],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Kiểm tập query/split, băm mỗi đường dẫn ảnh một lần và đếm trùng SHA."""
    membership = {}
    for split, ids in memberships.items():
        for qid in ids:
            if qid in membership:
                raise ValueError(f"ID query có phân tập lặp: {qid}")
            membership[qid] = split
    if set(membership) != set(queries):
        raise ValueError("Tập ID trong manifest query và split khác nhau")
    by_path = {}
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    by_sha: dict[str, set[str]] = defaultdict(set)
    for qid, row in queries.items():
        relative = row["image_path"]
        if relative not in by_path:
            by_path[relative] = digest_for(relative)
        digest = by_path[relative]
        by_sha[digest].add(membership[qid])
        by_split[membership[qid]][relative] += 1
    train_sha = {by_path[path] for path in by_split["train"]}
    overlap = {}
    for split in ("validation", "test"):
        paths = [name for name in by_split[split] if by_path[name] in train_sha]
        overlap[split] = {
            "records_with_train_sha": sum(by_split[split][name] for name in paths),
            "paths_with_train_sha": len(paths),
            "unique_train_sha": len({by_path[name] for name in paths}),
            "total_paths": len(by_split[split]),
        }
    return [
        {"image_path": rel, "image_sha256": digest, "image_group_id": digest}
        for rel, digest in sorted(by_path.items())
    ], {
        "grouping": "EXACT_SHA256_ONLY",
        "near_duplicate_status": "NOT_ASSESSED",
        "query_counts": {name: len(ids) for name, ids in memberships.items()},
        "cross_split_sha_groups": sum(len(names) > 1 for names in by_sha.values()),
        "train_overlap": overlap,
    }


def _raw_image_digest(dataset: Path, relative: str) -> str:
    full = image_path(dataset, relative)
    if full.stat().st_size <= 1024:
        with full.open("rb") as stream:
            if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"Ảnh là Git LFS pointer: {relative}")
    if not full.stat().st_size:
        raise ValueError(f"Tệp ảnh rỗng: {relative}")
    return sha256(full)


def verified_inventory(path: Path, expected_hash: str, revision: str) -> dict[str, str]:
    """Nhập SHA từ inventory đã xác minh và giữ nguyên thông tin revision nguồn."""
    if sha256(path) != expected_hash:
        raise ValueError("Inventory ảnh không khớp checksum nguồn")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload["revision"] != revision:
        raise ValueError("Inventory ảnh khác revision A2")
    result = {}
    for row in payload["files"]:
        relative, digest = row["path"], row["sha256"]
        if not relative.startswith("images/"):
            continue
        if relative in result or row.get("source_checksum_match") is not True:
            raise ValueError(f"Ảnh lặp hoặc checksum nguồn chưa đối chiếu: {relative}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("SHA ảnh không hợp lệ trong inventory")
        result[relative] = digest
    return result


def _read_queries(args: argparse.Namespace) -> Any:
    """Kiểm tra khóa duy nhất trước khi ghép ảnh với truy vấn."""
    queries = {}
    with args.queries.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["query_id"] in queries:
                    raise ValueError("Query ID lặp trong A2")
                queries[row["query_id"]] = row
    return queries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "queries", "splits", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    image_source = parser.add_mutually_exclusive_group(required=True)
    image_source.add_argument("--dataset", type=Path)
    image_source.add_argument("--verified-inventory", type=Path)
    args = parser.parse_args()
    try:
        pins = json.loads(args.protocol.read_text(encoding="utf-8"))
        read_hashes = {name: sha256(getattr(args, name)) for name in ("queries", "splits")}
        if any(pins.get(f"{name}_sha256") != digest for name, digest in read_hashes.items()):
            raise ValueError("Query hoặc split khác A2 đã ghim")
        memberships = json.loads(args.splits.read_text(encoding="utf-8-sig"))["query_ids"]
        if {name: len(ids) for name, ids in memberships.items()} != pins["split_counts"]:
            raise ValueError("Số query từng split khác A2 đã ghim")
        queries = _read_queries(args)
        if args.verified_inventory:
            hashes = verified_inventory(
                args.verified_inventory, pins["image_inventory_sha256"], pins["a2_revision"]
            )
            rows, audit = build_lineage(queries, memberships, hashes.__getitem__)
            audit["image_readback"] = "PINNED_SOURCE_INVENTORY"
            read_hashes["image_inventory"] = pins["image_inventory_sha256"]
        else:
            dataset = args.dataset.resolve(strict=True)
            rows, audit = build_lineage(
                queries, memberships, lambda rel: _raw_image_digest(dataset, rel)
            )
            audit["image_readback"] = "LOCAL_IMAGE_BYTES"
        args.out.mkdir(parents=True, exist_ok=False)
        lineage = args.out / "image_lineage.jsonl"
        with lineage.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        audit["input_sha256"] = read_hashes
        audit["image_lineage_sha256"] = sha256(lineage)
        (args.out / "image_lineage_receipt.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Image lineage A2: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
