# -*- coding: utf-8 -*-
r"""
Chia 4.369 ảnh duy nhất thành N cục ZIP gọn nhẹ (~1.092 ảnh/cục) KÈM 1 gói `pilot_50_stratified.zip`
(chứa đủ ảnh 144MP ở Part 3, ảnh 3×2 & 1×1 ở Part 4, ảnh lặp nhiều bài, và ảnh lễ hội/nhạc cụ/trang phục)
để duyệt Pilot trước khi mở chạy Full cả 4 Part.

Lệnh cập nhật nhanh Code + Notebook + gói Pilot 50 (KHÔNG cần nén lại 4 cục part_1..4_of_4.zip đã có):
  py "D:\DS201\DAn\DS201\scripts\split_images_into_parts_for_team.py" --num-parts 4 --refresh-code-and-pilot-only

Lệnh chia lại toàn bộ từ đầu:
  py "D:\DS201\DAn\DS201\scripts\split_images_into_parts_for_team.py" --num-parts 4
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def dump_jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")


def _captions(occs: list[dict[str, Any]]) -> dict[str, str]:
    """Gộp chú thích theo ảnh, giữ thứ tự xuất hiện."""
    captions_by_aid: dict[str, str] = {}
    for o in occs:
        aid = o["asset_id"]
        cap = (o.get("caption") or "").lower()
        if cap:
            captions_by_aid[aid] = captions_by_aid.get(aid, "") + " " + cap
    return captions_by_aid


def select_pilot_50_stratified(
    assets: list[dict[str, Any]],
    occs: list[dict[str, Any]],
    target_n: int = 50,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Chọn ~50 ảnh phân tầng có chủ đích."""
    occ_count_by_aid: Counter[str] = Counter(o["asset_id"] for o in occs)
    captions_by_aid = _captions(occs)

    picked_ids: list[str] = []
    stratum_by_aid: dict[str, str] = {}

    def add_pick(aid: str, reason: str) -> None:
        if aid not in stratum_by_aid and len(picked_ids) < target_n:
            picked_ids.append(aid)
            stratum_by_aid[aid] = reason

    # 1. Các ảnh biên cực đại (> 50 triệu pixel, gồm ảnh 144.097.280 pixel ở Part 3)
    by_pixels_desc = sorted(assets, key=lambda a: int(a.get("width") or 0) * int(a.get("height") or 0), reverse=True)
    for a in by_pixels_desc[:3]:
        px = int(a.get("width") or 0) * int(a.get("height") or 0)
        add_pick(a["asset_id"], f"extreme_large_pixels_{px}")

    # 2. Các ảnh suy biến siêu nhỏ (< 16px, gồm 3x2 và 1x1 ở Part 4)
    for a in assets:
        w, h = int(a.get("width") or 0), int(a.get("height") or 0)
        if w < 16 or h < 16:
            add_pick(a["asset_id"], f"degenerate_tiny_{w}x{h}")

    # 3. Ảnh dùng lại ở nhiều bài / nhiều lần xuất hiện (>= 3 occurrences)
    multi_occ_assets = sorted(assets, key=lambda a: occ_count_by_aid[a["asset_id"]], reverse=True)
    for a in multi_occ_assets[:10]:
        if occ_count_by_aid[a["asset_id"]] >= 2:
            add_pick(a["asset_id"], f"multi_occurrence_x{occ_count_by_aid[a['asset_id']]}")

    # 4. Ảnh giàu tương tác người – trang phục – nhạc cụ nhỏ – lễ hội (ưu tiên để kiểm tra NMS & quan hệ cầm/mặc/gõ)
    interaction_kws = ("hát xoan", "cồng chiêng", "đàn", "sáo", "trống", "áo dài", "nón", "rối nước", "kiệu", "xe bò", "múa")
    for a in assets:
        aid = a["asset_id"]
        txt = (captions_by_aid.get(aid, "") + " " + (a.get("file_title") or "").lower())
        if any(kw in txt for kw in interaction_kws):
            add_pick(aid, "crowded_costume_instrument_festival")
            if sum(1 for v in stratum_by_aid.values() if v == "crowded_costume_instrument_festival") >= 22:
                break

    # 5. Ảnh kiến trúc / phong cảnh / món ăn đơn lẻ (kiểm tra nhóm dễ 0/1 ROI hoặc NONE)
    scene_kws = ("chùa", "đình", "vịnh", "bánh", "phố cổ", "lăng", "cầu")
    for a in assets:
        aid = a["asset_id"]
        txt = (captions_by_aid.get(aid, "") + " " + (a.get("file_title") or "").lower())
        if any(kw in txt for kw in scene_kws):
            add_pick(aid, "architecture_landscape_or_single_dish")
            if len(picked_ids) >= target_n:
                break

    # Bổ sung đều nếu chưa đủ target_n
    for a in assets:
        if len(picked_ids) >= target_n:
            break
        add_pick(a["asset_id"], "uniform_fill")

    aid_set = set(picked_ids)
    # Giữ nguyên thứ tự gốc trong image_assets.jsonl
    selected_assets = [a for a in assets if a["asset_id"] in aid_set]
    return selected_assets, stratum_by_aid


def _batch_notebook(name: str, num_parts: int) -> dict[str, Any]:
    """Dùng notebook phát hành làm mẫu. Chỉ thay danh sách part trên Colab."""
    notebook = json.loads(Path(__file__).with_name(name).read_bytes())
    options = ["pilot_50_stratified"] + [f"part_{i}_of_{num_parts}" for i in range(1, num_parts + 1)]
    for cell in notebook["cells"]:
        for i, line in enumerate(cell["source"]):
            if line.startswith("TARGET_BATCH = ") and "# @param" in line:
                cell["source"][i] = line.split("# @param")[0] + "# @param " + json.dumps(options) + "\n"
                return notebook
    raise ValueError(f"Thiếu TARGET_BATCH trong {name}")


def build_shared_nb1(num_parts: int) -> dict[str, Any]:
    return _batch_notebook("NB1_EXTRACT_ENTITIES.ipynb", num_parts)


def build_shared_nb2(num_parts: int) -> dict[str, Any]:
    return _batch_notebook("NB2_EXTRACT_RELATIONS.ipynb", num_parts)


def pack_zip_bundle(
    zip_path: Path,
    bundle_assets: list[dict[str, Any]],
    bundle_occs: list[dict[str, Any]],
    docs_bytes: bytes,
    raw_blob_root: Path,
    extra_manifest: dict[str, Any] | None = None,
) -> float:
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data/processed/part_clean/image_assets.jsonl", dump_jsonl_bytes(bundle_assets))
        zf.writestr("data/processed/part_clean/document_images.jsonl", dump_jsonl_bytes(bundle_occs))
        zf.writestr("data/processed/part_clean/documents.jsonl", docs_bytes)
        if extra_manifest is not None:
            zf.writestr("PILOT_STRATA_MANIFEST.json", json.dumps(extra_manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        for arow in bundle_assets:
            blob_uri = arow["blob_uri"]
            local_abs = arow.get("local_abs_path")
            cand = Path(local_abs) if local_abs and Path(local_abs).exists() else (raw_blob_root / blob_uri)
            if not cand.exists():
                raise FileNotFoundError(f"Thiếu file ảnh: {cand}")
            zf.write(cand, arcname=f"blobs_store/part_blobs/{blob_uri}", compress_type=zipfile.ZIP_STORED)
    return round(zip_path.stat().st_size / (1024 * 1024), 2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split 4,369 unique images + create stratified Pilot 50 bundle.")
    p.add_argument("--num-parts", type=int, default=4)
    p.add_argument("--pilot-size", type=int, default=50)
    p.add_argument(
        "--refresh-code-only",
        action="store_true",
        help="Xuất code và notebook khóa revision vào thư mục gv_v23_pinned.",
    )
    p.add_argument(
        "--refresh-code-and-pilot-only",
        action="store_true",
        help="Chỉ cập nhật 2 script, 2 notebook và gói pilot_50_stratified.zip (giữ nguyên part_1..4_of_4.zip đã nén!).",
    )
    p.add_argument("--root-dir", type=Path, default=Path(r"D:\DS201\DAn"))
    p.add_argument("--out-dir", type=Path, default=Path(r"D:\DS201\DAn\MKGRAG_TEAM_BATCHES"))
    return p.parse_args()


class _BatchBuilder:
    """Tách khâu đóng gói mã, pilot và các phần dữ liệu."""


    def run(self) -> None:
        self.t0 = time.time()
        self.args = parse_args()
        self.num_parts = self.args.num_parts

        root_dir = self.args.root_dir.resolve()
        self.clean_dir = root_dir / "DS201" / "data" / "processed" / "full_crawl_clean"
        self.raw_blob_root = root_dir / "Data_crawl" / "wiki-cultural"
        scripts_dir = Path(__file__).resolve().parent
        self.out_dir = self.args.out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)

        s1_script = scripts_dir / "step1_extract_image_entities_roi.py"
        s2_script = scripts_dir / "step2_extract_image_relations_sgg.py"
        assert s1_script.exists() and s2_script.exists()

        # 1. Cập nhật 2 script & 2 notebook mới nhất
        code_dir = self.out_dir / "gv_v23_pinned"
        code_dir.mkdir(exist_ok=True)
        for source in (s1_script, s2_script, scripts_dir / "gv_relations.py", scripts_dir / "gv_hf_revision.py", scripts_dir / "wiki1421-gv-revisions.json"):
            shutil.copy2(source, code_dir / source.name)
        (code_dir / "NB1_EXTRACT_ENTITIES.ipynb").write_text(
            json.dumps(build_shared_nb1(self.num_parts), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (code_dir / "NB2_EXTRACT_RELATIONS.ipynb").write_text(
            json.dumps(build_shared_nb2(self.num_parts), ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if self.args.refresh_code_only:
            print(
                json.dumps(
                    {
                        "status": "CODE_AND_NOTEBOOKS_V2_3_REFRESHED_ZERO_ZIPS_TOUCHED",
                        "updated_files": [
                            "step1_extract_image_entities_roi.py",
                            "step2_extract_image_relations_sgg.py",
                            "gv_relations.py",
                            "NB1_EXTRACT_ENTITIES.ipynb",
                            "NB2_EXTRACT_RELATIONS.ipynb",
                        ],
                        "elapsed_seconds": round(time.time() - self.t0, 3),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
            return

        self.assets = load_jsonl(self.clean_dir / "image_assets.jsonl")
        self._pilot()
        if not self.args.refresh_code_and_pilot_only:
            self._parts()

    def _pilot(self) -> None:
        self.occs = load_jsonl(self.clean_dir / "document_images.jsonl")
        self.docs_bytes = (self.clean_dir / "documents.jsonl").read_bytes()

        # 2. Luôn tạo gói `pilot_50_stratified.zip` chứa đủ ca khó (144MP, 3x2, 1x1, multi-occ, nhạc cụ/trang phục)
        pilot_assets, pilot_strata = select_pilot_50_stratified(self.assets, self.occs, target_n=self.args.pilot_size)
        pilot_aids = {a["asset_id"] for a in pilot_assets}
        pilot_occs = [o for o in self.occs if o["asset_id"] in pilot_aids]
        self.strata_counts = Counter(pilot_strata.values())
        pilot_manifest = {
            "pilot_assets_count": len(pilot_assets),
            "pilot_occurrences_count": len(pilot_occs),
            "strata_summary": dict(self.strata_counts),
            "stratum_by_asset_id": pilot_strata,
        }
        pilot_zip_path = self.out_dir / "pilot_50_stratified.zip"
        self.pilot_mb = pack_zip_bundle(pilot_zip_path, pilot_assets, pilot_occs, self.docs_bytes, self.raw_blob_root, extra_manifest=pilot_manifest)
        print(f"  [OK Pilot Phân Tầng] pilot_50_stratified.zip: {len(pilot_assets)} ảnh ({dict(self.strata_counts)}) -> {self.pilot_mb} MB", flush=True)

        if self.args.refresh_code_and_pilot_only:
            manifest_path = self.out_dir / "BATCHES_MANIFEST.json"
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
            existing_manifest["status"] = "PILOT50_AND_TEAM_PARTS_READY_V2_2"
            existing_manifest["pipeline_version"] = "2.2.0-feedback-hardened"
            existing_manifest["pilot_50"] = {
                "zip_file": "pilot_50_stratified.zip",
                "images": len(pilot_assets),
                "occurrences": len(pilot_occs),
                "size_mb": self.pilot_mb,
                "strata": dict(self.strata_counts),
            }
            manifest_path.write_text(json.dumps(existing_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                json.dumps(
                    {
                        "status": "CODE_NOTEBOOKS_AND_PILOT50_REFRESHED",
                        "pilot_zip": str(pilot_zip_path),
                        "pilot_size_mb": self.pilot_mb,
                        "pilot_strata": dict(self.strata_counts),
                        "elapsed_seconds": round(time.time() - self.t0, 2),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
            return

    def _parts(self) -> None:
        # 3. Nếu không bật --refresh-code-and-pilot-only thì đóng gói cả N part_1..N_of_N.zip
        total_assets = len(self.assets)
        base_sz = total_assets // self.num_parts
        rem = total_assets % self.num_parts
        cur = 0
        parts_info: list[dict[str, Any]] = []

        for p_idx in range(1, self.num_parts + 1):
            p_len = base_sz + (1 if p_idx <= rem else 0)
            part_assets = self.assets[cur : cur + p_len]
            cur += p_len
            part_aids = {a["asset_id"] for a in part_assets}
            part_occs = [o for o in self.occs if o["asset_id"] in part_aids]

            zip_name = f"part_{p_idx}_of_{self.num_parts}.zip"
            t_p = time.time()
            sz_mb = pack_zip_bundle(self.out_dir / zip_name, part_assets, part_occs, self.docs_bytes, self.raw_blob_root)
            print(f"  [Xong {zip_name}] {len(part_assets)} ảnh -> {sz_mb} MB ({round(time.time() - t_p, 1)}s)", flush=True)
            parts_info.append({"part_id": p_idx, "zip_file": zip_name, "images": len(part_assets), "size_mb": sz_mb})

        manifest = {
            "status": "PILOT50_AND_TEAM_PARTS_READY",
            "folder": str(self.out_dir),
            "pilot_50": {"zip_file": "pilot_50_stratified.zip", "size_mb": self.pilot_mb, "strata": dict(self.strata_counts)},
            "batches": parts_info,
            "elapsed_seconds": round(time.time() - self.t0, 2),
        }
        (self.out_dir / "BATCHES_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    _BatchBuilder().run()


if __name__ == "__main__":
    main()
