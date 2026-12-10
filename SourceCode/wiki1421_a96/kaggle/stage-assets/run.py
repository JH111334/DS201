"""Ghim bộ cài H1 và trọng số Jina trong output Kaggle CPU riêng tư."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("/kaggle/working")
REPO = "jinaai/jina-clip-v2"
REVISION = "e10d47f5691d0454a0fb5d13f46f2199b74cb436"
WEIGHT_SHA = "eff4c0a13ab4de71a9927a56968fef44e626920ff935e503f1bd3e6ec797062d"
WEIGHT_BYTES = 1_730_688_642
WHEELS = (
    "transformers-4.51.3-py3-none-any.whl",
    "tokenizers-0.21.4-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "huggingface_hub-0.36.2-py3-none-any.whl",
    "timm-1.0.31-py3-none-any.whl",
    "einops-0.8.2-py3-none-any.whl",
    "ftfy-6.3.1-py3-none-any.whl",
    "pyvi-0.1.1-py2.py3-none-any.whl",
    "sklearn_crfsuite-0.5.0-py2.py3-none-any.whl",
    "python_crfsuite-0.9.12-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
)


def verified_download(url: str, path: Path, size: int, digest: str) -> str:
    """Công bố tệp sau khi kiểm byte và SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    try:
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
             "--retry-max-time", "420", "--connect-timeout", "20", "--max-time", "420",
             "--output", str(temporary), url],
            check=True, timeout=870,
        )
        with temporary.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if temporary.stat().st_size != size or actual != digest:
            raise ValueError(f"Sai byte hoặc SHA-256: {path.name}")
        temporary.rename(path)
        return actual
    finally:
        temporary.unlink(missing_ok=True)


def stage_wheel(filename: str) -> str:
    """Chọn đúng wheel Linux theo tên đã khóa và đối soát với PyPI."""
    name, version, _ = filename.split("-", 2)
    with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as response:
        release = json.load(response)
    asset = next(item for item in release["urls"] if item["filename"] == filename)
    return verified_download(asset["url"], ROOT / "wheels" / filename,
                             asset["size"], asset["digests"]["sha256"])


def main() -> None:
    """Chuẩn bị mount offline mà không dùng GPU hoặc dữ liệu câu hỏi."""
    if not ROOT.is_dir():
        raise ValueError("Cần runtime Kaggle")
    receipt = dict(status="FAILED", revision=REVISION, role="DEV_A96", repo=REPO,
                   gpu_used=False, training_executed=False, python=sys.version.split()[0])
    try:
        receipt["wheels_sha256"] = {filename: stage_wheel(filename) for filename in WHEELS}
        receipt["weight_sha256"] = verified_download(
            f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors",
            ROOT / "jina" / "model.safetensors", WEIGHT_BYTES, WEIGHT_SHA,
        )
        receipt.update(status="STAGED_VERIFIED", weight_bytes=WEIGHT_BYTES)
    except (KeyError, OSError, StopIteration, ValueError, subprocess.SubprocessError) as error:
        receipt["error"] = str(error)
    result = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    (ROOT / "stage-receipt.json").write_text(result, encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
