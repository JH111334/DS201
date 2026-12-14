"""Kiểm tra tệp và giải nén đầu vào đã khóa."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

JINA = "e10d47f5691d0454a0fb5d13f46f2199b74cb436"
H1_ARCHIVE = "dffe2f77abc9dd9386443503e4b9488f722e710429d407fa155c551cf5c51733"
H1_TREE = "e7e45f50aa192cc5b451a17fc294054da1da3fc897665c5ead6713f8f6ddf7ab"
WEIGHT = "eff4c0a13ab4de71a9927a56968fef44e626920ff935e503f1bd3e6ec797062d"
INVENTORIES = {
    "base": "3f9f90b79d2c5998737c1beb4efd0eeb88393982cc3f8b289188ec4383b01378",
    "vision": "730fc5677ce7438c9bc8f33dcf82760000b714ac3b1b4a7494bfe3da7b1443c6",
}
ADAPTERS = {
    "adapter": "869d994ebdbb9714faab687e955b72a6df7e5cd553db1bbe3fd5f787f3ff3193",
    "rag_adapter": "ec1115365465c378e71eb689824682cc0365def2d0be4ba4c4ca3114129becf9",
}
CONFIG = "6e8c2b712c1362291be27c3e4aea62a07850d29152a7f3025dba19acdbcbda99"
def _sha(path: Path) -> str:
    """Tính SHA-256 theo luồng."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checked(path: Path, digest: str) -> Path:
    if not path.is_file() or _sha(path) != digest:
        raise ValueError(f"Thiếu tệp hoặc sai SHA-256 của {path.name}")
    return path


def _link(source: Path, target: Path) -> None:
    """Dùng lại tệp trọng số chỉ đọc, không sao chép sang đĩa tạm."""
    source = source.resolve(strict=True)
    if target.exists() and target.resolve() == source:
        return
    target.symlink_to(source, target_is_directory=source.is_dir())


def _metadata(dataset: Path, work: Path) -> None:
    """Chỉ lấy thông tin phục vụ truy xuất trực tiếp từ gói H1 đã xác thực."""
    package = dataset / "inputs-a96.zip"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        source = Path(tmp)
        with ZipFile(_checked(package, H1_ARCHIVE)) as archive:
            archive.extractall(source)
        for name in ("native", "hub", "encoder"):
            shutil.copytree(source / name, work / name, dirs_exist_ok=True)
        for name in ("row_map.json", "protocol.json", "DEV_A96-preflight-input.json", "filter_receipt.json"):
            shutil.copyfile(source / name, work / name)
