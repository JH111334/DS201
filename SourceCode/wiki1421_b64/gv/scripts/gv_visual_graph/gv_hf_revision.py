"""Nạp snapshot Hub đúng revision và kiểm checksum trước khi dùng G_v."""

from dataclasses import dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
from typing import TypedDict


class FileIdentity(TypedDict, total=False):
    size: int
    sha256: str
    git_blob_sha1: str


@dataclass(frozen=True)
class ModelPin:
    repo_id: str
    revision: str
    files: dict[str, FileIdentity]

    @property
    def identity(self) -> str:
        return f"{self.repo_id}@{self.revision}"


LOCK_SHA256 = "af57ad350cf8ea0faeef9009dde7539aa4aa9bb5454a6215cd0b04c982a5ad9c"


def read_pins() -> tuple[ModelPin, ModelPin]:
    lock = Path(__file__).with_name("wiki1421-gv-revisions.json").read_bytes()
    if hashlib.sha256(lock).hexdigest() != LOCK_SHA256:
        raise RuntimeError("Checksum không khớp manifest revision G_v.")
    models = json.loads(lock)["models"]
    dino, qwen = (
        ModelPin(model["repo_id"], model["revision"], model["files"])
        for model in (models["dino"], models["qwen"])
    )
    return dino, qwen


DINO, QWEN = read_pins()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_snapshot(snapshot: Path, pin: ModelPin) -> None:
    if snapshot.name != pin.revision:
        raise RuntimeError(f"Snapshot khác revision đã khóa: {pin.identity}.")
    for name, identity in pin.files.items():
        path = snapshot / name
        if not path.is_file() or path.stat().st_size != identity["size"]:
            raise RuntimeError(f"Tệp snapshot thiếu hoặc sai kích thước: {name}.")
        if "sha256" in identity:
            valid = file_sha256(path) == identity["sha256"]
        else:
            with path.open("rb") as stream:
                prefix = f"blob {identity['size']}\0".encode("ascii")
                digest = hashlib.file_digest(stream, partial(hashlib.sha1, prefix, usedforsecurity=False))
            valid = digest.hexdigest() == identity["git_blob_sha1"]
        if not valid:
            raise RuntimeError(f"Checksum không khớp snapshot: {name}.")


def verified_snapshot(pin: ModelPin) -> str:
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(repo_id=pin.repo_id, revision=pin.revision, allow_patterns=list(pin.files)))
    verify_snapshot(snapshot, pin)
    return str(snapshot)
