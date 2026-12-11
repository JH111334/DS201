# -*- coding: utf-8 -*-
r"""
Chia 4.369 ảnh duy nhất thành N cục ZIP gọn nhẹ (~1.092 ảnh/cục) KÈM 1 gói `pilot_50_stratified.zip`
(chứa đủ ảnh 144MP ở Part 3, ảnh 3×2 & 1×1 ở Part 4, ảnh lặp nhiều bài, và ảnh lễ hội/nhạc cụ/trang phục)
để duyệt Pilot trước khi mở chạy Full cả 4 Part theo đúng khuyến nghị trong `DS310/feedback.md`!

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


def select_pilot_50_stratified(
    assets: list[dict[str, Any]],
    occs: list[dict[str, Any]],
    target_n: int = 50,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Chọn ~50 ảnh phân tầng có chủ đích theo đúng tiêu chí trong DS310/feedback.md."""
    occ_count_by_aid: Counter[str] = Counter(o["asset_id"] for o in occs)
    captions_by_aid: dict[str, str] = {}
    for o in occs:
        aid = o["asset_id"]
        cap = (o.get("caption") or "").lower()
        if cap:
            captions_by_aid[aid] = captions_by_aid.get(aid, "") + " " + cap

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


def build_shared_nb1(num_parts: int) -> dict[str, Any]:
    batch_options = ['"pilot_50_stratified"'] + [f'"part_{i}_of_{num_parts}"' for i in range(1, num_parts + 1)]
    opts_str = ", ".join(batch_options)
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"id": "hdr_shared_nb1"},
                "source": [
                    "# NOTEBOOK 1 (v2.3 — DÙNG CHUNG QUA DRIVE SHARE) — Extract Entity / ROI Trong Hình (`Grounding DINO`)\n",
                    "\n",
                    "- Chạy mượt trên **mọi GPU (`T4`, `L4`, `A100`)** — tự động chỉnh `batch_size` an toàn, không cần sửa code tay.\n",
                    "- Mặc định `RUN_TAG = \"v23_pinned\"` tách riêng thư mục làm việc (`work_<batch>_v23_pinned/`) để không đè lên kết quả lượt Pilot cũ."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "s_nb1_c1"},
                "outputs": [],
                "source": [
                    "# @title CELL 1: Mount Google Drive, Kiểm Tra GPU & Kiểm Tra Các Gói Trên Folder Chung\n",
                    "from google.colab import drive\n",
                    "from pathlib import Path\n",
                    "import torch\n",
                    "\n",
                    "drive.mount('/content/drive')\n",
                    "if torch.cuda.is_available():\n",
                    "    p = torch.cuda.get_device_properties(0)\n",
                    "    print(f'GPU: {p.name} ({p.total_memory / (1024**3):.2f} GB VRAM)')\n",
                    "else:\n",
                    "    raise RuntimeError('Chưa bật GPU! Vào Runtime -> Change runtime type -> chọn GPU (T4 / L4 / A100).')\n",
                    "\n",
                    "!pip install -q \"transformers>=4.49.0\" accelerate pillow numpy psutil\n",
                    "\n",
                    "DRIVE_DIR = Path('/content/drive/MyDrive/MKGRAG_TEAM_BATCHES')\n",
                    "if not DRIVE_DIR.exists():\n",
                    "    cands = list(Path('/content/drive/.shortcut-targets-by-id').glob('*/MKGRAG_TEAM_BATCHES'))\n",
                    "    if cands:\n",
                    "        DRIVE_DIR = cands[0]\n",
                    "assert DRIVE_DIR.exists(), 'Không thấy MKGRAG_TEAM_BATCHES! Nhớ Add shortcut vào My Drive.'\n",
                    "print('Folder chung:', DRIVE_DIR)\n",
                    "print('Các gói ZIP sẵn sàng:', [z.name for z in sorted(DRIVE_DIR.glob('*.zip')) if not z.name.startswith('gv_result_')])"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "s_nb1_c2"},
                "outputs": [],
                "source": [
                    "# @title CELL 2: Chọn `TARGET_BATCH` & Chạy Bước 1 (v2.3)\n",
                    "import json, os, shutil, subprocess, sys, time, zipfile\n",
                    "from pathlib import Path\n",
                    "\n",
                    f"TARGET_BATCH = \"pilot_50_stratified\"  # @param [{opts_str}]\n",
                    "RUN_TAG = \"v23_pinned\"  # @param {type:\"string\"}\n",
                    "\n",
                    "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n",
                    "t_wall_0 = time.time()\n",
                    "tag = TARGET_BATCH\n",
                    "if not RUN_TAG.startswith('v23_pinned') or not RUN_TAG.replace('_', '').replace('-', '').isalnum():\n",
                    "    raise ValueError('RUN_TAG phải bắt đầu bằng v23_pinned.')\n",
                    "run_suffix = f'_{RUN_TAG}'\n",
                    "work_folder = f'work_{tag}{run_suffix}'\n",
                    "\n",
                    "zpath = DRIVE_DIR / f'{tag}.zip'\n",
                    "script_src = DRIVE_DIR / 'gv_v23_pinned' / 'step1_extract_image_entities_roi.py'\n",
                    "assert zpath.exists(), f'Không thấy {zpath} trên Google Drive!'\n",
                    "assert script_src.exists(), f'Không thấy {script_src}!'\n",
                    "\n",
                    "ws = Path(f'/content/ws_{tag}{run_suffix}')\n",
                    "clean_dir = ws / 'data' / 'processed' / 'part_clean'\n",
                    "blob_root = ws / 'blobs_store' / 'part_blobs'\n",
                    "unpack_marker = ws / '.unpack_verified.json'\n",
                    "local_script = ws / 'step1_extract_image_entities_roi.py'\n",
                    "\n",
                    "ckpt_dir = DRIVE_DIR / work_folder / 'ckpt_step1_entities'\n",
                    "out_dir = DRIVE_DIR / work_folder / 'step1_entities_out'\n",
                    "ckpt_dir.mkdir(parents=True, exist_ok=True)\n",
                    "out_dir.mkdir(parents=True, exist_ok=True)\n",
                    "\n",
                    "t_unp = time.time()\n",
                    "need_unpack = not unpack_marker.exists()\n",
                    "if not need_unpack:\n",
                    "    assets_chk = [json.loads(ln) for ln in (clean_dir / 'image_assets.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]\n",
                    "    if any(not (blob_root / a['blob_uri']).exists() for a in assets_chk):\n",
                    "        print('Phát hiện thiếu blob từ lần giải nén trước -> giải nén lại sạch sẽ!')\n",
                    "        shutil.rmtree(ws, ignore_errors=True)\n",
                    "        need_unpack = True\n",
                    "\n",
                    "if need_unpack:\n",
                    "    ws.mkdir(parents=True, exist_ok=True)\n",
                    "    print(f'Đang giải nén {zpath.name} vào SSD Colab...')\n",
                    "    with zipfile.ZipFile(zpath, 'r') as zf:\n",
                    "        zf.extractall(ws)\n",
                    "    assets_chk = [json.loads(ln) for ln in (clean_dir / 'image_assets.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]\n",
                    "    missing_blobs = [a['blob_uri'] for a in assets_chk if not (blob_root / a['blob_uri']).exists()]\n",
                    "    assert not missing_blobs, f'Giải nén thiếu {len(missing_blobs)} blobs!'\n",
                    "    unpack_marker.write_text(json.dumps({'verified_blobs': len(assets_chk)}), encoding='utf-8')\n",
                    "unpack_sec = round(time.time() - t_unp, 2)\n",
                    "print(f'[OK] Đã kiểm chứng đủ 100% file ảnh trên SSD ({unpack_sec}s) | Thư mục lưu: {work_folder}')\n",
                    "\n",
                    "shutil.copy2(script_src, local_script)\n",
                    "for name in ('gv_hf_revision.py', 'wiki1421-gv-revisions.json'):\n",
                    "    shutil.copy2(script_src.with_name(name), ws / name)\n",
                    "t_sub = time.time()\n",
                    "cmd = [\n",
                    "    sys.executable, '-u', str(local_script),\n",
                    "    '--clean-dir', str(clean_dir),\n",
                    "    '--blob-root', str(blob_root),\n",
                    "    '--checkpoint-dir', str(ckpt_dir),\n",
                    "    '--output-dir', str(out_dir),\n",
                    "    '--shard-size', '200'\n",
                    "]\n",
                    "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "for line in proc.stdout:\n",
                    "    print(line, end='', flush=True)\n",
                    "if proc.wait() != 0:\n",
                    "    raise RuntimeError(f'Lỗi ở Bước 1 của {tag}!')\n",
                    "sub_sec = round(time.time() - t_sub, 2)\n",
                    "print(f'\\n[XONG 100% NB1 CHO {tag} ({work_folder})] Unpack={unpack_sec}s | Subprocess={sub_sec}s | Tổng={round(time.time()-t_wall_0, 2)}s')\n",
                    "print(f'==> Tiếp theo: mở NB2_EXTRACT_RELATIONS.ipynb và chọn đúng TARGET_BATCH = \"{tag}\", RUN_TAG = \"{RUN_TAG}\"')"
                ],
            },
        ],
    }


def build_shared_nb2(num_parts: int) -> dict[str, Any]:
    batch_options = ['"pilot_50_stratified"'] + [f'"part_{i}_of_{num_parts}"' for i in range(1, num_parts + 1)]
    opts_str = ", ".join(batch_options)
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"id": "hdr_shared_nb2"},
                "source": [
                    "# NOTEBOOK 2 (v2.3 — DÙNG CHUNG QUA DRIVE SHARE) — Extract Relation (`Qwen2.5-VL-7B` + `BBox_union` + `SigLIP`)\n",
                    "\n",
                    "- Hỗ trợ chính thức `--quantize-mode` (`auto`: tự dùng `nf4` 4-bit trên `T4`, tự dùng `bfloat16` gốc trên `L4 / A100` — không cần dán vá code tay).\n",
                    "- Giữ đúng `TARGET_BATCH` và `RUN_TAG` đã chạy ở Notebook 1 (với Pilot xuất ra `gv_result_pilot_50_stratified_v23_pinned.zip` tách biệt hoàn toàn với lượt cũ)."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "s_nb2_c1"},
                "outputs": [],
                "source": [
                    "# @title CELL 1: Mount Google Drive, Kiểm Tra GPU (T4 / L4 / A100) & Cài Thư Viện\n",
                    "from google.colab import drive\n",
                    "from pathlib import Path\n",
                    "import torch\n",
                    "\n",
                    "drive.mount('/content/drive')\n",
                    "if torch.cuda.is_available():\n",
                    "    p = torch.cuda.get_device_properties(0)\n",
                    "    maj, _ = torch.cuda.get_device_capability(0)\n",
                    "    print(f'GPU: {p.name} ({p.total_memory / (1024**3):.2f} GB VRAM) | sm_{maj}x | hw_bf16={maj >= 8}')\n",
                    "else:\n",
                    "    raise RuntimeError('Chưa bật GPU! Hãy chọn GPU T4, L4 hoặc A100.')\n",
                    "\n",
                    "!pip install -q \"transformers>=4.49.0\" \"bitsandbytes>=0.45.0\" accelerate qwen-vl-utils pillow numpy psutil\n",
                    "\n",
                    "DRIVE_DIR = Path('/content/drive/MyDrive/MKGRAG_TEAM_BATCHES')\n",
                    "if not DRIVE_DIR.exists():\n",
                    "    cands = list(Path('/content/drive/.shortcut-targets-by-id').glob('*/MKGRAG_TEAM_BATCHES'))\n",
                    "    if cands:\n",
                    "        DRIVE_DIR = cands[0]\n",
                    "assert DRIVE_DIR.exists(), 'Không thấy MKGRAG_TEAM_BATCHES! Nhớ Add shortcut vào My Drive.'\n",
                    "print('Folder chung:', DRIVE_DIR)\n",
                    "print('Các gói kết quả hiện có:', [z.name for z in sorted(DRIVE_DIR.glob('gv_result_*.zip'))])"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "s_nb2_c2"},
                "outputs": [],
                "source": [
                    "# @title CELL 2: Chọn `TARGET_BATCH`, `RUN_TAG`, `QUANTIZE_MODE` & Chạy Bước 2 (v2.3)\n",
                    "import json, os, shutil, subprocess, sys, time, zipfile\n",
                    "from pathlib import Path\n",
                    "\n",
                    f"TARGET_BATCH = \"pilot_50_stratified\"  # @param [{opts_str}]\n",
                    "RUN_TAG = \"v23_pinned\"  # @param {type:\"string\"}\n",
                    "QUANTIZE_MODE = \"auto\"  # @param [\"auto\", \"none\", \"nf4\"]\n",
                    "\n",
                    "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n",
                    "t_wall_0 = time.time()\n",
                    "tag = TARGET_BATCH\n",
                    "if not RUN_TAG.startswith('v23_pinned') or not RUN_TAG.replace('_', '').replace('-', '').isalnum():\n",
                    "    raise ValueError('RUN_TAG phải bắt đầu bằng v23_pinned.')\n",
                    "run_suffix = f'_{RUN_TAG}'\n",
                    "work_folder = f'work_{tag}{run_suffix}'\n",
                    "\n",
                    "zpath = DRIVE_DIR / f'{tag}.zip'\n",
                    "script_src = DRIVE_DIR / 'gv_v23_pinned' / 'step2_extract_image_relations_sgg.py'\n",
                    "step1_jsonl = DRIVE_DIR / work_folder / 'step1_entities_out' / 'image_entities_roi.jsonl'\n",
                    "\n",
                    "assert zpath.exists(), f'Không thấy {zpath}!'\n",
                    "assert script_src.exists(), f'Không thấy {script_src}!'\n",
                    "assert step1_jsonl.exists(), f'Chưa thấy kết quả Entity tại {step1_jsonl}! Hãy chạy Notebook 1 với đúng TARGET_BATCH=\"{tag}\" và RUN_TAG=\"{RUN_TAG}\" trước.'\n",
                    "\n",
                    "ws = Path(f'/content/ws_{tag}{run_suffix}')\n",
                    "clean_dir = ws / 'data' / 'processed' / 'part_clean'\n",
                    "blob_root = ws / 'blobs_store' / 'part_blobs'\n",
                    "unpack_marker = ws / '.unpack_verified.json'\n",
                    "local_script = ws / 'step2_extract_image_relations_sgg.py'\n",
                    "\n",
                    "ckpt_dir = DRIVE_DIR / work_folder / 'ckpt_step2_relations'\n",
                    "out_dir = DRIVE_DIR / work_folder / 'step2_scene_graph_out'\n",
                    "ckpt_dir.mkdir(parents=True, exist_ok=True)\n",
                    "out_dir.mkdir(parents=True, exist_ok=True)\n",
                    "\n",
                    "t_unp = time.time()\n",
                    "need_unpack = not unpack_marker.exists()\n",
                    "if not need_unpack:\n",
                    "    assets_chk = [json.loads(ln) for ln in (clean_dir / 'image_assets.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]\n",
                    "    if any(not (blob_root / a['blob_uri']).exists() for a in assets_chk):\n",
                    "        shutil.rmtree(ws, ignore_errors=True)\n",
                    "        need_unpack = True\n",
                    "\n",
                    "if need_unpack:\n",
                    "    ws.mkdir(parents=True, exist_ok=True)\n",
                    "    print(f'Đang giải nén {zpath.name} vào SSD Colab...')\n",
                    "    with zipfile.ZipFile(zpath, 'r') as zf:\n",
                    "        zf.extractall(ws)\n",
                    "    assets_chk = [json.loads(ln) for ln in (clean_dir / 'image_assets.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]\n",
                    "    assert all((blob_root / a['blob_uri']).exists() for a in assets_chk), 'Thiếu blob sau giải nén!'\n",
                    "    unpack_marker.write_text(json.dumps({'verified_blobs': len(assets_chk)}), encoding='utf-8')\n",
                    "unpack_sec = round(time.time() - t_unp, 2)\n",
                    "shutil.copy2(script_src, local_script)\n",
                    "for name in ('gv_hf_revision.py', 'wiki1421-gv-revisions.json'):\n",
                    "    shutil.copy2(script_src.with_name(name), ws / name)\n",
                    "\n",
                    "env_txt = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)\n",
                    "(out_dir / 'COLAB_ENV_VERSIONS.txt').write_text(env_txt, encoding='utf-8')\n",
                    "\n",
                    "t_sub = time.time()\n",
                    "cmd = [\n",
                    "    sys.executable, '-u', str(local_script),\n",
                    "    '--step1-entities-jsonl', str(step1_jsonl),\n",
                    "    '--clean-dir', str(clean_dir),\n",
                    "    '--blob-root', str(blob_root),\n",
                    "    '--checkpoint-dir', str(ckpt_dir),\n",
                    "    '--output-dir', str(out_dir),\n",
                    "    '--subphase', 'all',\n",
                    "    '--quantize-mode', QUANTIZE_MODE,\n",
                    "    '--shard-size', '100'\n",
                    "]\n",
                    "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "for line in proc.stdout:\n",
                    "    print(line, end='', flush=True)\n",
                    "if proc.wait() != 0:\n",
                    "    raise RuntimeError(f'Lỗi ở Bước 2 của {tag}!')\n",
                    "sub_sec = round(time.time() - t_sub, 2)\n",
                    "\n",
                    "t_zip = time.time()\n",
                    "zip_stem = f'gv_result_{tag}{run_suffix}'\n",
                    "res_zip_base = DRIVE_DIR / zip_stem\n",
                    "out_zip = shutil.make_archive(str(res_zip_base), 'zip', root_dir=out_dir)\n",
                    "zip_sec = round(time.time() - t_zip, 2)\n",
                    "sz = Path(out_zip).stat().st_size / (1024 * 1024)\n",
                    "\n",
                    "wall_meta = {\n",
                    "    'target_batch': tag,\n",
                    "    'run_tag': RUN_TAG,\n",
                    "    'quantize_mode': QUANTIZE_MODE,\n",
                    "    'unpack_sec': unpack_sec,\n",
                    "    'subprocess_total_sec': sub_sec,\n",
                    "    'zip_archive_sec': zip_sec,\n",
                    "    'wall_clock_total_sec': round(time.time() - t_wall_0, 2),\n",
                    "    'zip_size_mb': round(sz, 2),\n",
                    "}\n",
                    "(DRIVE_DIR / work_folder / 'WALL_CLOCK_BENCHMARK.json').write_text(json.dumps(wall_meta, indent=2), encoding='utf-8')\n",
                    "print('\\n=== ĐỒNG HỒ ĐO THỰC TẾ TOÀN TRÌNH ===')\n",
                    "print(json.dumps(wall_meta, indent=2))\n",
                    "print(f'[XONG 100% {tag} ({work_folder})] File kết quả tại: {out_zip} ({sz:.2f} MB)')"
                ],
            },
        ],
    }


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


def main() -> None:
    t0 = time.time()
    args = parse_args()
    num_parts = args.num_parts

    root_dir = args.root_dir.resolve()
    clean_dir = root_dir / "DS201" / "data" / "processed" / "full_crawl_clean"
    raw_blob_root = root_dir / "Data_crawl" / "wiki-cultural"
    scripts_dir = Path(__file__).resolve().parent
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    s1_script = scripts_dir / "step1_extract_image_entities_roi.py"
    s2_script = scripts_dir / "step2_extract_image_relations_sgg.py"
    assert s1_script.exists() and s2_script.exists()

    # 1. Cập nhật 2 script & 2 notebook mới nhất
    code_dir = out_dir / "gv_v23_pinned"
    code_dir.mkdir(exist_ok=True)
    for source in (s1_script, s2_script, scripts_dir / "gv_hf_revision.py", scripts_dir / "wiki1421-gv-revisions.json"):
        shutil.copy2(source, code_dir / source.name)
    (code_dir / "NB1_EXTRACT_ENTITIES.ipynb").write_text(
        json.dumps(build_shared_nb1(num_parts), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (code_dir / "NB2_EXTRACT_RELATIONS.ipynb").write_text(
        json.dumps(build_shared_nb2(num_parts), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.refresh_code_only:
        print(
            json.dumps(
                {
                    "status": "CODE_AND_NOTEBOOKS_V2_3_REFRESHED_ZERO_ZIPS_TOUCHED",
                    "updated_files": [
                        "step1_extract_image_entities_roi.py",
                        "step2_extract_image_relations_sgg.py",
                        "NB1_EXTRACT_ENTITIES.ipynb",
                        "NB2_EXTRACT_RELATIONS.ipynb",
                    ],
                    "elapsed_seconds": round(time.time() - t0, 3),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    assets = load_jsonl(clean_dir / "image_assets.jsonl")
    occs = load_jsonl(clean_dir / "document_images.jsonl")
    docs_bytes = (clean_dir / "documents.jsonl").read_bytes()

    # 2. Luôn tạo gói `pilot_50_stratified.zip` chứa đủ ca khó (144MP, 3x2, 1x1, multi-occ, nhạc cụ/trang phục)
    pilot_assets, pilot_strata = select_pilot_50_stratified(assets, occs, target_n=args.pilot_size)
    pilot_aids = {a["asset_id"] for a in pilot_assets}
    pilot_occs = [o for o in occs if o["asset_id"] in pilot_aids]
    strata_counts = Counter(pilot_strata.values())
    pilot_manifest = {
        "pilot_assets_count": len(pilot_assets),
        "pilot_occurrences_count": len(pilot_occs),
        "strata_summary": dict(strata_counts),
        "stratum_by_asset_id": pilot_strata,
    }
    pilot_zip_path = out_dir / "pilot_50_stratified.zip"
    pilot_mb = pack_zip_bundle(pilot_zip_path, pilot_assets, pilot_occs, docs_bytes, raw_blob_root, extra_manifest=pilot_manifest)
    print(f"  [OK Pilot Phân Tầng] pilot_50_stratified.zip: {len(pilot_assets)} ảnh ({dict(strata_counts)}) -> {pilot_mb} MB", flush=True)

    if args.refresh_code_and_pilot_only:
        manifest_path = out_dir / "BATCHES_MANIFEST.json"
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        existing_manifest["status"] = "PILOT50_AND_TEAM_PARTS_READY_V2_2"
        existing_manifest["pipeline_version"] = "2.2.0-feedback-hardened"
        existing_manifest["pilot_50"] = {
            "zip_file": "pilot_50_stratified.zip",
            "images": len(pilot_assets),
            "occurrences": len(pilot_occs),
            "size_mb": pilot_mb,
            "strata": dict(strata_counts),
        }
        manifest_path.write_text(json.dumps(existing_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "CODE_NOTEBOOKS_AND_PILOT50_REFRESHED",
                    "pilot_zip": str(pilot_zip_path),
                    "pilot_size_mb": pilot_mb,
                    "pilot_strata": dict(strata_counts),
                    "elapsed_seconds": round(time.time() - t0, 2),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    # 3. Nếu không bật --refresh-code-and-pilot-only thì đóng gói cả N part_1..N_of_N.zip
    total_assets = len(assets)
    base_sz = total_assets // num_parts
    rem = total_assets % num_parts
    cur = 0
    parts_info: list[dict[str, Any]] = []

    for p_idx in range(1, num_parts + 1):
        p_len = base_sz + (1 if p_idx <= rem else 0)
        part_assets = assets[cur : cur + p_len]
        cur += p_len
        part_aids = {a["asset_id"] for a in part_assets}
        part_occs = [o for o in occs if o["asset_id"] in part_aids]

        zip_name = f"part_{p_idx}_of_{num_parts}.zip"
        t_p = time.time()
        sz_mb = pack_zip_bundle(out_dir / zip_name, part_assets, part_occs, docs_bytes, raw_blob_root)
        print(f"  [Xong {zip_name}] {len(part_assets)} ảnh -> {sz_mb} MB ({round(time.time() - t_p, 1)}s)", flush=True)
        parts_info.append({"part_id": p_idx, "zip_file": zip_name, "images": len(part_assets), "size_mb": sz_mb})

    manifest = {
        "status": "PILOT50_AND_TEAM_PARTS_READY",
        "folder": str(out_dir),
        "pilot_50": {"zip_file": "pilot_50_stratified.zip", "size_mb": pilot_mb, "strata": dict(strata_counts)},
        "batches": parts_info,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "BATCHES_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
