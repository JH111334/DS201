"""Ghép mã Wiki1421 B64 trong thư mục mới sau khi xác minh SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
BASE = ROOT.with_name("wiki1421_a96")


def verified_file(path: Path, expected: str) -> bytes:
    """Đọc nguyên byte của một tệp đã ghim."""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 lệch: {path.name}")
    return payload


def assemble(output: Path) -> None:
    """Ghi một cây mã tái lập gồm snapshot A96 và phần thay đổi B64."""
    manifest = json.loads((ROOT / "source-manifest.json").read_bytes())
    for name, digest in manifest["artifacts"].items():
        verified_file(ROOT / name, digest)
    if output.exists():
        raise FileExistsError(f"Thư mục đầu ra đã tồn tại: {output}")
    with TemporaryDirectory(dir=output.parent) as temp:
        project = Path(temp) / "wiki1421_b64"
        for origin, files in ((BASE, manifest["base_files"]), (ROOT / "overlay", manifest["overlay_files"])):
            for name, digest in files.items():
                target = project / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(verified_file(origin / name, digest))
        project.rename(output)


def main() -> None:
    """Nhận đường dẫn cho cây mã mới và ghép mã cục bộ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.out.resolve())


if __name__ == "__main__":
    main()
