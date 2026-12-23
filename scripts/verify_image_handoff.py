"""Kiểm đối soát gói ảnh ngoài pilot với metadata đã bàn giao."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def index(data: list[dict[str, Any]], *fields: str) -> dict:
    result = {tuple(row[field] for field in fields): row for row in data}
    require(len(result) == len(data), f"DUPLICATE_KEY {fields}")
    return result


def checksums(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.strip().removeprefix("*")
        relative = PurePosixPath(name)
        require(
            bool(re.fullmatch("[a-f0-9]{64}", digest)) and name not in result
            and name == relative.as_posix() and not relative.is_absolute()
            and bool(relative.parts) and ".." not in relative.parts
            and ":" not in name and chr(92) not in name,
            "INVALID_OR_DUPLICATE_CHECKSUM_ENTRY",
        )
        result[name] = digest
    require(bool(result), "EMPTY_CHECKSUM_MANIFEST")
    return result


def verify_files(root: Path, entries: dict[str, str]) -> int:
    root = root.resolve()
    total = 0
    for name, digest in entries.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"MISSING_OR_EXTERNAL_FILE {name}")
        require(sha256(path) == digest, f"CHECKSUM_MISMATCH {name}")
        total += path.stat().st_size
    return total


def _check_coverage(coverage, by_doc):
    """Đối chiếu độ phủ của từng tài liệu với liên kết."""
    statuses = Counter()
    for key, record in coverage.items():
        group = by_doc[key]
        located = {r["local_path"] for r in group if r.get("local_path")}
        missing = sum(not row.get("local_path") for row in group)
        status = "HAS_BYTES" if located else ("NO_LOCAL_PATH" if group else "NO_IMAGE_ROW")
        require(
            (len(group), len(located), missing, status)
            == (record["row_count"], record["unique_stored_assets"], record["rows_without_local_path"],
                record["status"]),
            "DOCUMENT_COVERAGE_MISMATCH",
        )
        statuses[status] += 1
    return statuses

def _verify_asset_inventory(
    *,
    index_dir,
    pilot_root,
    paths,
    asset_root,
    coverage,
    expected,
    statuses,
    occurrences,
    joined,
):
    """Xác minh đường dẫn, mã băm và dung lượng tài sản."""
    entries = checksums(index_dir / "SHA256SUMS.txt")
    old = checksums(pilot_root / "SHA256SUMS.txt")
    overlap = paths.keys() & old.keys()
    require(paths == entries and all(entries[name] == old[name] for name in overlap), "ASSET_SET_OR_HASH_DRIFT")
    inventory = {p.relative_to(asset_root).as_posix() for p in (asset_root / "images").rglob("*") if p.is_file()}
    require(inventory == entries.keys(), "EXTRACTED_ASSET_INVENTORY_MISMATCH")
    require(
        len(coverage) == expected["remaining_docs"] and statuses == expected["coverage"]
        and len(occurrences) == expected["occurrences"]
        and len(occurrences) - len(joined) == expected["occurrences_without_local_path"]
        and len(entries) == expected["paths"] and len(overlap) == expected["shared_paths_with_pilot"],
        "COVERAGE_SUMMARY_MISMATCH",
    )
    rgb = sum(name.startswith("images/_rgb/") for name in entries)
    require((len(entries) - rgb, rgb) == (expected["original_or_rendition"], expected["rgb"]),
            "STORAGE_VARIANT_COUNTS_MISMATCH")
    size = verify_files(asset_root, entries)
    require(size == expected["bytes"], "BYTE_TOTAL_MISMATCH")
    return entries, overlap, rgb, size

def _join_occurrences(package, index_dir, coverage):
    """Đối chiếu các lần xuất hiện với liên kết gốc."""
    links = index(rows(package / "manifests/document_images.jsonl"), "parent_doc_id", "image_id")
    occurrences = index(rows(index_dir / "occurrences.jsonl"), "doc_id", "image_id")
    original_occurrences = index(rows(package / "manifests/images.jsonl"), "doc_id", "image_id")
    require(
        occurrences == {key: row for key, row in original_occurrences.items() if key[:1] in coverage},
        "SOURCE_OCCURRENCE_OR_RIGHTS_DRIFT",
    )
    expected_links = {key for key in links if key[:1] in coverage}
    joined = set()
    by_doc = defaultdict(list)
    paths = {}
    for key, row in occurrences.items():
        require(key[:1] in coverage and row["parent_doc_id"] == key[0], "ORPHAN_OCCURRENCE_DOCUMENT")
        by_doc[key[:1]].append(row)
        if row.get("local_path"):
            require(key in links and all(row.get(k) == v for k, v in links[key].items()), "LINK_MISMATCH")
            joined.add(key)
        else:
            require(key not in expected_links, "MANIFEST_LINK_WITHOUT_BYTES")
        for path_field, hash_field, prefix in (
            ("local_path", "sha256", "images/_assets/"),
            ("derived_path", "derived_sha256", "images/_rgb/"),
        ):
            name = row.get(path_field)
            if name:
                digest = row.get(hash_field)
                require(
                    bool(digest) and name.startswith(prefix) and PurePosixPath(name).stem == digest
                    and paths.setdefault(name, digest) == digest,
                    "OCCURRENCE_PATH_IDENTITY_MISMATCH",
                )
    require(joined == expected_links, "INCOMPLETE_MANIFEST_LINK_COVERAGE")
    return occurrences, joined, by_doc, paths

def verify(package: Path, pilot_root: Path, index_dir: Path, asset_root: Path) -> dict:
    metadata = checksums(package / "SHA256SUMS.txt")
    require({
        "03_normalized/canonical_docs.jsonl", "manifests/sources.jsonl",
        "manifests/document_images.jsonl", "manifests/images.jsonl",
    } <= metadata.keys(), "UNPINNED_METADATA_INPUT")
    verify_files(package, metadata)
    expected = json.loads((index_dir / "coverage.json").read_bytes())
    coverage = index(rows(index_dir / "document_coverage.jsonl"), "doc_id")
    sources = index(rows(index_dir / "sources.jsonl"), "doc_id")
    require(bool(sources), "EMPTY_SOURCES")
    registry = index(rows(package / "manifests/sources.jsonl"), "doc_id")
    pilot = index(rows(package / "03_normalized/canonical_docs.jsonl"), "doc_id")
    require(
        pilot.keys() <= registry.keys() and coverage.keys() == sources.keys() == registry.keys() - pilot.keys(),
        "PILOT_COMPLEMENT_MISMATCH",
    )
    require(
        all(row == registry[key] and row["dataset_release"] == expected["release"]
            and row["revision_id"] == coverage[key]["revision_id"] for key, row in sources.items()),
        "SOURCE_RELEASE_OR_REVISION_MISMATCH",
    )

    occurrences, joined, by_doc, paths = _join_occurrences(package, index_dir, coverage)

    statuses = _check_coverage(coverage, by_doc)

    entries, overlap, rgb, size = _verify_asset_inventory(
        index_dir=index_dir,
        pilot_root=pilot_root,
        paths=paths,
        asset_root=asset_root,
        coverage=coverage,
        expected=expected,
        statuses=statuses,
        occurrences=occurrences,
        joined=joined,
    )
    return {
        "verdict": "PASS_COMPLEMENT_BYTES_AND_MANIFEST_JOIN",
        "release": expected["release"],
        "metadata_checksums": len(metadata),
        "asset_checksums": len(entries),
        "asset_bytes": size,
        "rgb_files": rgb,
        "shared_paths_with_pilot": len(overlap),
        "documents": len(coverage),
        "document_coverage": dict(statuses),
        "registry_links": len(joined),
        "rows_without_local_path": len(occurrences) - len(joined),
        "rights_status_with_bytes": dict(Counter(occurrences[key]["rights_status"] for key in joined)),
        "rights_status_without_bytes": dict(Counter(row["rights_status"] for key, row in occurrences.items()
                                                    if key not in joined)),
        "asset_manifest_sha256": sha256(index_dir / "SHA256SUMS.txt"),
        "audit_coverage_matrix": {
            "EXERCISED_PASS": ["asset_sha256_all", "exact_pilot_complement", "registry_source_revision",
                               "registry_link_provenance", "document_and_path_census", "occurrence_and_rights_parity"],
            "STATIC_READ_ONLY": ["license_statements_as_published_in_the_source_manifest"],
            "UNSCANNED_OR_SKIPPED_BRANCHES": ["full_canonical_ingest", "full_image_decode",
                                             "dataset_admission", "full_postgresql_load"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("package", "pilot-root", "index-dir", "asset-root", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.package, args.pilot_root, args.index_dir, args.asset_root)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(report["verdict"])


if __name__ == "__main__":
    main()
