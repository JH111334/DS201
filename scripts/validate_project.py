"""Kiểm cấu trúc cộng tác, provenance và boundary trước publish."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("LICENSE", "README.md", "AGENTS.md", "pyproject.toml", "configs/baseline.json", "configs/core-manifest.json", "registries/sources.json", "schemas/input.schema.json", "schemas/output.schema.json", "Documents/README.md", "Documents/TOPIC.md", "Documents/ARCHITECTURE.md", "Documents/DATA.md", "Documents/EXPERIMENTS.md", "Documents/PROGRESS.md", "Documents/DECISIONS.md", "Documents/COLLABORATION.md")
FORBIDDEN_PARTS = {".agents", ".codex", ".obsidian", "Documenting", "Personal", "APIs", "Keys"}
FORBIDDEN_DOCUMENTS = {"HOME", "Global", "General", "References", "Decision-Making"}
NETWORK_IMPORTS = {"requests", "httpx", "urllib", "socket", "openai", "huggingface_hub", "kaggle"}


def validate(root: Path = ROOT) -> list[str]:
    """Chặn personal tree, credential pattern và source ngoài manifest."""
    errors = [f"Thiếu {name}" for name in REQUIRED if not (root / name).is_file()]
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if set(relative.parts) & {".git", "__pycache__", ".venv", "artifacts"}:
            continue
        if set(relative.parts) & FORBIDDEN_PARTS or (relative.parts[0] == "Documents" and set(relative.parts[1:]) & FORBIDDEN_DOCUMENTS):
            errors.append(f"Cấu trúc ngoài phạm vi cộng tác: {relative}")
        if path.is_file() and path.name.startswith(".env"):
            errors.append(f"Cấu hình credential: {relative}")
        if path.is_file() and path.suffix in {".py", ".md", ".json", ".toml", ".txt", ".yml"}:
            text = path.read_text(encoding="utf-8")
            if re.search(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)", text):
                errors.append(f"Credential pattern: {relative}")
            if "C:" + "\\Users\\" in text or "CS406-Visual-" + "Asset-Retrieval" in text or "DS201-Temporal-" + "Retrieval-Learning" in text:
                errors.append(f"Personal path/context: {relative}")
    for path in (root / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = {item.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for item in node.names}
        imports.update(node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module)
        if imports & NETWORK_IMPORTS:
            errors.append(f"Core phụ thuộc mạng: {path.relative_to(root)}")
    return errors


def validate_manifests(root: Path = ROOT) -> list[str]:
    """Kiểm core hashes, source pin và mọi execution gate đóng."""
    errors = []
    core = json.loads((root / "configs/core-manifest.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for pattern in ("src/**/*.py", "schemas/*.json") for p in root.glob(pattern)}
    if actual != core["files"]:
        errors.append("Core manifest stale hoặc thêm source ngoài manifest")
    if (root / ".git").exists():
        tracked = set(subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines())
        if not set(actual).issubset(tracked):
            errors.append("Core manifest có source chưa được Git theo dõi")
    config = json.loads((root / "configs/baseline.json").read_text(encoding="utf-8"))
    for key in ("inference_enabled", "training_enabled", "dataset_download_enabled", "model_download_enabled"):
        if config.get(key) is not False:
            errors.append(f"Execution gate phải đóng: {key}")
    source = json.loads((root / "registries/sources.json").read_text(encoding="utf-8"))
    if source["code"]["revision"] != "e9cc3f5728bb8cf1d3904614532a7345db0f0f47" or source["code"]["license"] != "Apache-2.0":
        errors.append("Upstream pin/license sai")
    if "MIT License" not in (root / "LICENSE").read_text(encoding="utf-8"):
        errors.append("Thiếu MIT license")
    return errors


def main() -> int:
    """In verdict cấu trúc/secret/core không nâng thành benchmark."""
    try:
        errors = validate() + validate_manifests()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors = [f"Validator fail-closed: {type(exc).__name__}: {exc}"]
    for error in errors:
        print(f"FAIL: {error}")
    if errors:
        return 1
    print("Project validation: PASS; clean team structure; core/source pins valid; execution disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
