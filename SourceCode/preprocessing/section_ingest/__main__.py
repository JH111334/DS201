
"""Xuất canonical đã kiểm thành bundle SQL semeval v2.2."""

import argparse
import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .assets import ALLOWED_INGEST_MODES
from .mapping import map_document

TABLE_KEYS = {
    "documents": ("doc_id",),
    "document_sections": ("doc_id", "section_key"),
    "document_blocks": ("doc_id", "block_id"),
    "image_assets": ("asset_id",),
    "document_images": ("occurrence_id",),
    "text_units": ("unit_id",),
    "holds": ("doc_id", "block_id", "reason"),
}


def file_sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _csv_row(row: Mapping[str, Any]) -> str:
    fields = []
    for value in row.values():
        if value is None:
            fields.append(r"\N")
        else:
            if isinstance(value, (dict, list)):
                value = _json(value)
            fields.append('"' + str(value).replace('"', '""') + '"')
    return ",".join(fields) + "\n"


def _write_loader(columns, output):
    """Xuất lệnh nạp bảng theo thứ tự phụ thuộc và ghi nhận SHA-256."""
    commands = [r"\set ON_ERROR_STOP on", "BEGIN;"]
    for table in TABLE_KEYS:
        if table in columns:
            names = ",".join(columns[table])
            commands.append(
                rf"\copy semeval.{table} ({names}) FROM '{table}.csv' "
                r"WITH (FORMAT csv, HEADER true, NULL '\N')"
            )
    commands += [
        "CALL semeval.assert_integrity();",
        "CALL semeval.assert_section_integrity();",
        "COMMIT;",
    ]
    (output / "load_semeval.sql").write_text("\n".join(commands) + "\n", encoding="utf8")
    files = {
        file.relative_to(output).as_posix(): {"bytes": file.stat().st_size, "sha256": file_sha(file)}
        for file in sorted(output.rglob("*")) if file.is_file()
    }
    return files

def _write_row(*, table, row, seen, output, media, columns, counts) -> None:
    """Từ chối khóa trùng có nội dung khác trước khi ghi CSV."""
    identity = (table, *(row.get(k) for k in TABLE_KEYS[table]))
    encoded = _json(row)
    row_hash = hashlib.sha256(encoded.encode()).hexdigest()
    if identity in seen:
        if seen[identity] != row_hash:
            raise ValueError(f"CONFLICTING_DUPLICATE_ROW {identity}")
        return
    seen[identity] = row_hash
    with (output / (table + ".jsonl")).open("a", encoding="utf8") as stream:
        stream.write(encoded + "\n")
    media.record(table, row)
    if table != "holds":
        path = output / (table + ".csv")
        with path.open("a", encoding="utf8", newline="") as stream:
            if table not in columns:
                columns[table] = tuple(row)
                csv.writer(stream, lineterminator="\n").writerow(row)
            if columns[table] != tuple(row):
                raise ValueError(f"ROW_COLUMNS_CHANGED {table}")
            stream.write(_csv_row(row))
    counts[table] += 1

class _MediaSummary:
    """Tách số lần xuất hiện khỏi số ảnh phân biệt theo mã tài sản."""

    def __init__(self) -> None:
        self.byte_verified_occ = 0
        self.metadata_only_occ = 0
        self.mpo_occ = 0
        self.mpo_assets: set[str] = set()
        self.exif_occ = 0
        self.exif_assets: set[str] = set()
        self.derived_occ = 0
        self.derived_assets: set[str] = set()
        self.aux_frame_warnings = 0
        self.holds_by_reason: dict[str, int] = {}

    def record(self, table: str, row: Mapping[str, Any]) -> None:
        if table == "document_images":
            meta = row.get("metadata") or {}
            if meta.get("verification_tier") == "BYTES_VERIFIED":
                self.byte_verified_occ += 1
            else:
                self.metadata_only_occ += 1
            src_media = meta.get("source_media") or {}
            aid = str(row.get("asset_id") or "")
            if src_media.get("mpo_normalized"):
                self.mpo_occ += 1
                self.mpo_assets.add(aid)
            if src_media.get("exif_transposed"):
                self.exif_occ += 1
                self.exif_assets.add(aid)
            if src_media.get("auxiliary_frame_warning"):
                self.aux_frame_warnings += 1
            deriv = meta.get("normalized_derivative")
            if isinstance(deriv, dict) and deriv.get("verified"):
                self.derived_occ += 1
                self.derived_assets.add(aid)
        elif table == "holds":
            reason_key = str(row.get("reason") or "UNKNOWN")
            self.holds_by_reason[reason_key] = self.holds_by_reason.get(reason_key, 0) + 1

    def summary(self, asset_count: int) -> dict[str, Any]:
        return {
            "byte_verified_occurrences": self.byte_verified_occ,
            "metadata_only_occurrences": self.metadata_only_occ,
            "unique_verified_assets": asset_count,
            "mpo_normalized_occurrences": self.mpo_occ,
            "mpo_normalized_unique_assets": len(self.mpo_assets),
            "exif_transposed_occurrences": self.exif_occ,
            "exif_transposed_unique_assets": len(self.exif_assets),
            "derived_rgb_verified_occurrences": self.derived_occ,
            "derived_rgb_verified_unique_assets": len(self.derived_assets),
            "auxiliary_frame_warnings_count": self.aux_frame_warnings,
            "holds_by_reason": dict(sorted(self.holds_by_reason.items())),
        }

def _write_document(line: bytes, digest, asset_root, output, ingest_mode, *, preserve_source_doc_id, seen, media, columns, counts) -> None:
    """Cập nhật mã băm kể cả khi dòng dữ liệu rỗng."""
    digest.update(line)
    if not line.strip():
        return
    for table, rows in map_document(
        json.loads(line.decode("utf-8-sig")),
        asset_root,
        output,
        ingest_mode=ingest_mode,
        preserve_source_doc_id=preserve_source_doc_id,
    ).items():
        for row in rows:
            _write_row(
                table=table,
                row=row,
                seen=seen,
                output=output,
                media=media,
                columns=columns,
                counts=counts,
            )


def export_bundle(
    source: Path,
    asset_root: Path | None,
    output: Path,
    expected_sha256: str | None = None,
    *,
    ingest_mode: str = "byte_verified",
    preserve_source_doc_id: bool = True,
) -> dict[str, Any]:
    """Ghi JSONL, CSV, blob và loader. READY xuất hiện sau cùng."""
    if ingest_mode not in ALLOWED_INGEST_MODES:
        raise ValueError(f"INVALID_INGEST_MODE: {ingest_mode!r}")
    if ingest_mode == "byte_verified" and (asset_root is None or not asset_root.is_dir()):
        raise ValueError("ASSET_ROOT_NOT_FOUND")
    expected = file_sha(source)
    if expected_sha256 is not None and expected != expected_sha256:
        raise ValueError("CANONICAL_INPUT_HASH_MISMATCH")
    output.mkdir(parents=True, exist_ok=False)
    counts = dict.fromkeys(TABLE_KEYS, 0)
    columns: dict[str, tuple[str, ...]] = {}
    seen: dict[tuple[Any, ...], str] = {}
    digest = hashlib.sha256()
    media = _MediaSummary()
    try:
        with source.open("rb") as raw:
            for line in raw:
                _write_document(
                    line, digest, asset_root, output, ingest_mode,
                    preserve_source_doc_id=preserve_source_doc_id,
                    seen=seen, media=media, columns=columns, counts=counts,
                )
        if digest.hexdigest() != expected or file_sha(source) != expected:
            raise ValueError("CANONICAL_INPUT_CHANGED")
        if not counts["documents"]:
            raise ValueError("EMPTY_CANONICAL_INPUT")
        files = _write_loader(columns, output)
        asset_verification_summary = media.summary(counts["image_assets"])
        manifest = {
            "schema_version": "semeval-v2.2",
            "producer": "ds201-section-ingest",
            "ingest_mode": ingest_mode,
            "verification_tier": "BYTES_VERIFIED" if ingest_mode == "byte_verified" else "METADATA_ONLY_REMOTE_BYTES",
            "input_sha256": expected,
            "counts": counts,
            "asset_verification_summary": asset_verification_summary,
            "files": files,
        }
        (output / "MANIFEST.json").write_text(_json(manifest) + "\n", encoding="utf8")
        (output / "READY").write_text("Bundle complete.\n", encoding="utf8")
        return manifest
    except Exception:
        (output / "FAILED").write_text("Use a fresh output directory.\n", encoding="utf8")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input-sha256")
    parser.add_argument("--ingest-mode", choices=ALLOWED_INGEST_MODES, default="byte_verified")
    args = parser.parse_args()
    result = export_bundle(
        args.input,
        args.asset_root,
        args.out,
        args.input_sha256,
        ingest_mode=args.ingest_mode,
    )
    print(_json(result["counts"]))


if __name__ == "__main__":
    main()
