"""Chuẩn bị snapshot và adapter CulturalPangea trên một phiên Kaggle CPU riêng."""

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

ROOT = Path("/kaggle/working")
ADAPTER_FOLDER = "https://drive.google.com/drive/folders/1w7iygIxnZ8o8-8X8-gopOwfq49GaqTiV"
ADAPTER_FILES = (
    ("adapter_config.json", 983, "19TqTt0PpkRDBt5_bVOyQcEC8Q7c3peEV",
     "1e45c99b97d91e5dd92f7a7220f6e21af1d050b1a04311cd244ed17da0974c4b"),
    ("adapter_model.safetensors", 40_400_200, "1FypTB_FUswBPmec_ehDKqeCqftlG9I1f",
     "869d994ebdbb9714faab687e955b72a6df7e5cd553db1bbe3fd5f787f3ff3193"),
    ("run_config.json", 2_064, "1e0CsDpV17S49uiVNAIc65FpLs8c18jPv",
     "c86f79d253a55ab55e1445398cfdc279b0e6f87a06b1773b424b5cd8af7eabcd"),
)


class Snapshot(NamedTuple):
    """Danh tính và inventory của một snapshot đầy đủ."""

    role: str
    repo: str
    revision: str
    license_id: str
    license_url: str
    files: tuple[tuple[str, int, str], ...]


SOURCES = (
    Snapshot(
        "base", "neulab/CulturalPangea-7B",
        "5df045f3d042a66ee07b340ea1ce8b50e96fa58f", "Apache-2.0",
        "https://huggingface.co/neulab/CulturalPangea-7B/tree/5df045f3d042a66ee07b340ea1ce8b50e96fa58f",
        (
            ("added_tokens.json", 80,
             "6a475432c61f8d6154d10d28c37671a36e5717daf3d15002a988968fee54a500"),
            ("config.json", 1_905,
             "eefed31b999ef01b4a5861d9ebb35303013166cf4f654d9836e500b65d815fb6"),
            ("generation_config.json", 248,
             "eea6735f058019c875227b53de54f34353f01bbdbb0e9d8fc6474567e1334c29"),
            ("model-00001-of-00004.safetensors", 4_782_170_496,
             "d1eb88094dc8c8dfaa22381d77b08c38ab8dc2eede623fabb9caacfeec9b3788"),
            ("model-00002-of-00004.safetensors", 4_826_336_384,
             "c71f2191f2406737fdf3a94990542ca321eb76ca4b88b3a4414084d078974fb3"),
            ("model-00003-of-00004.safetensors", 4_826_329_032,
             "d41468bb67df758776647a450888802ae077635eeb851b24664c339b4a2dccca"),
            ("model-00004-of-00004.safetensors", 1_436_564_128,
             "e6fdf4f7c7c8f179445cc284282fd4463f0a9834ffacb4bab789ede624fee53e"),
            ("model.safetensors.index.json", 77_017,
             "b96dc539483c8024100bf7a22ca03dc182598380c58c6d73038da6980b97a6f6"),
            ("special_tokens_map.json", 367,
             "f4f79e08d97f4d1c87f8d89264f525c8789da3b73b3bb55d1e12f692f41a7b1b"),
            ("tokenizer.json", 7_028_015,
             "f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8"),
            ("tokenizer_config.json", 1_325,
             "b22566a5a31c085f6c4d4462edc352a65e394a052f434c0b64b34527eaeeed7c"),
            ("vocab.json", 2_776_833,
             "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        ),
    ),
    Snapshot(
        "vision", "openai/clip-vit-large-patch14-336",
        "ce19dc912ca5cd21c8a653c79e251e808ccabcd1", "MIT",
        "https://github.com/openai/CLIP/blob/main/LICENSE",
        (
            ("config.json", 4_757,
             "51b1c14aabcdf639c4a0370eeda1010b773bbe1df78319c7d0f5882c22ac0ac0"),
            ("preprocessor_config.json", 316,
             "d253881f65322dc546df59cf925a408e5538b8ecb5a1b496cdd36af9992686d4"),
            ("pytorch_model.bin", 1_711_974_081,
             "c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801"),
        ),
    ),
)


def digest_of(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size != size or digest_of(path) != sha256:
        raise ValueError(f"Sai kích thước hoặc SHA-256: {path.name}")


def stage_file(url: str, path: Path, size: int, sha256: str) -> None:
    """Tải vào tệp tạm rồi kiểm byte và SHA-256 trước khi đưa vào snapshot."""
    if path.exists():
        verify(path, size, sha256)
        return
    temporary = path.with_name(f".{path.name}.partial")
    try:
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
             "--connect-timeout", "20", "--max-time", "900", "--retry-max-time", "1800",
             "--max-filesize", str(max(size, 1 << 20)), "--output", str(temporary), url],
            check=True, timeout=1850,
        )
        verify(temporary, size, sha256)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def stage_snapshot(root: Path, snapshot: Snapshot) -> dict:
    """Xuất thư mục revision và inventory cho runner CulturalPangea."""
    target = root / snapshot.role / snapshot.revision
    target.mkdir(parents=True, exist_ok=True)
    files = {name: digest for name, _, digest in snapshot.files}
    if set(p.name for p in target.iterdir()).difference(files):
        raise ValueError(f"Snapshot chứa tệp ngoài inventory: {target.name}")
    for name, size, digest in snapshot.files:
        source = f"https://huggingface.co/{snapshot.repo}/resolve/{snapshot.revision}/{name}"
        stage_file(source, target / name, size, digest)
        print(f"SHA-256 đạt {snapshot.role}/{name} ({size:,} byte)", flush=True)
    inventory = root / f"{snapshot.role}-inventory.json"
    write_json(inventory, {
        "source": f"https://huggingface.co/{snapshot.repo}/tree/{snapshot.revision}",
        "repo": snapshot.repo,
        "revision": snapshot.revision,
        "license": snapshot.license_id,
        "license_source": snapshot.license_url,
        "files": files,
    })
    return {
        "snapshot": target.relative_to(root).as_posix(),
        "inventory": inventory.name,
        "inventory_sha256": digest_of(inventory),
        "bytes": sum(size for _, size, _ in snapshot.files),
    }


def stage_adapter(root: Path) -> dict:
    """Lấy đúng ba tệp adapter G1 đã bàn giao."""
    target = root / "adapter"
    target.mkdir(exist_ok=True)
    files = {name: digest for name, _, _, digest in ADAPTER_FILES}
    if {path.name for path in target.iterdir()}.difference(files):
        raise ValueError("Thư mục adapter chứa tệp ngoài inventory")
    for name, size, drive_id, digest in ADAPTER_FILES:
        url = f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"
        stage_file(url, target / name, size, digest)
        print(f"SHA-256 đạt adapter/{name} ({size:,} byte)", flush=True)
    return {
        "snapshot": target.name,
        "source": ADAPTER_FOLDER,
        "files": files,
        "bytes": sum(size for _, size, _, _ in ADAPTER_FILES),
    }


def main() -> None:
    """Công bố receipt sau khi kiểm hết hai snapshot và adapter G1."""
    if not ROOT.is_dir():
        raise ValueError("Cần runtime Kaggle CPU")
    planned = {
        ROOT / snapshot.role / snapshot.revision / name: size
        for snapshot in SOURCES for name, size, _ in snapshot.files
    }
    planned.update({ROOT / "adapter" / name: size for name, size, _, _ in ADAPTER_FILES})
    receipt = {
        "schema_version": "ds201-pangea-kaggle-staging-v1",
        "status": "FAILED",
        "payload_bytes": sum(planned.values()),
        "gpu_used": False,
        "training_executed": False,
        "staged": {},
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        missing = sum(size for path, size in planned.items() if not path.is_file())
        if shutil.disk_usage(ROOT).free < missing:
            raise ValueError(f"Dung lượng trống thấp hơn {missing:,} byte còn thiếu")
        receipt["staged"]["adapter"] = stage_adapter(ROOT)
        for snapshot in SOURCES:
            receipt["staged"][snapshot.role] = stage_snapshot(ROOT, snapshot)
        receipt["status"] = "STAGED_VERIFIED"
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        receipt["error"] = str(error)
    receipt["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(ROOT / "stage-receipt.json", receipt)
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
