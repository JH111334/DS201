"""CulturalPangea seams backed by the byte-pinned VCVQA runner."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit

NATIVE_ROOT = Path(__file__).with_name("vcvqa_native")
NATIVE_PINS = {
    "score_vqa": "63e79fabde6d6198e181273d4868739b072570a3980f0c1c0c98acd5f02fc558",
    "run_vqa": "e712055e99370887a1d2167ea2af49f7e28868ed0cad9b25173118c9a4b8d1f3",
    "pangea": "f13781a49b530987b9d318335e86d2e17f42d964b37505281ad216041d6db3e4",
}
_NATIVE_LOCK = RLock()
_TENSOR_NAME = re.compile(r"(\.lora_[AB])\.default(?=\.)")
_PASSAGE_KEYS = {"unit_id", "doc_id", "text", "source_url"}


def file_sha256(path: Path) -> str:
    """Hash a file without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def native_modules() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Load verified native modules under the names their source imports."""
    with _NATIVE_LOCK:
        paths = {name: (NATIVE_ROOT / f"{name}.py").resolve() for name in NATIVE_PINS}
        for name, path in paths.items():
            if file_sha256(path) != NATIVE_PINS[name]:
                raise ValueError(f"Native VCVQA source changed: {path.name}")
            existing = sys.modules.get(name)
            source_file = getattr(existing, "__file__", None)
            if existing is not None and (
                source_file is None or Path(source_file).resolve() != path
            ):
                raise ValueError(f"Conflicting Python module loaded: {name}")
        introduced = []
        try:
            for name, path in paths.items():
                if name in sys.modules:
                    continue
                module = ModuleType(name)
                module.__file__ = str(path)
                module.__spec__ = importlib.util.spec_from_file_location(name, path)
                sys.modules[name] = module
                introduced.append(name)
                # Read checked source bytes directly, bypassing cached bytecode.
                source = path.read_bytes()
                if hashlib.sha256(source).hexdigest() != NATIVE_PINS[name]:
                    raise ValueError(f"Native VCVQA source changed during import: {name}")
                exec(compile(source, str(path), "exec"), module.__dict__)
        except BaseException:
            for name in reversed(introduced):
                sys.modules.pop(name, None)
            raise
        return sys.modules["run_vqa"], sys.modules["pangea"], sys.modules["score_vqa"]


@contextmanager
def native_prompt(runner: ModuleType, prompt: str) -> Iterator[None]:
    """Use one configured prompt with native Pangea image and chat templates."""
    with _NATIVE_LOCK, patch.object(runner, "PROMPT", prompt):
        yield


@dataclass(frozen=True)
class RenderedEvidence:
    text: str
    passages: list[dict[str, str]]
    rendered_units: dict[str, str]
    trace: list[dict[str, Any]]
    evidence_token_count: int


def check_model_text(text: str, label: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Missing {label}")
    if any(marker in text for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
        raise ValueError(f"Chat control token in {label}")


def validate_packet(
    candidate_doc_ids: Sequence[str],
    passages: Sequence[Mapping[str, str]],
) -> None:
    """Validate the H1 Full packet without changing source order or metadata."""
    if not isinstance(candidate_doc_ids, list) or len(candidate_doc_ids) > 10:
        raise ValueError("H1 candidate_doc_ids must be a list of at most ten items")
    if any(not isinstance(x, str) or not x.strip() for x in candidate_doc_ids):
        raise ValueError("Invalid candidate doc ID")
    if len(set(candidate_doc_ids)) != len(candidate_doc_ids) or len(passages) > 4:
        raise ValueError("Duplicate candidate document or excess passages")
    seen: set[str] = set()
    for row in passages:
        if set(row) != _PASSAGE_KEYS:
            raise ValueError("Native passage fields must contain only source and text")
        for name, value in row.items():
            check_model_text(value, name)
        url = urlsplit(row["source_url"])
        if row["doc_id"] not in candidate_doc_ids or row["unit_id"] in seen:
            raise ValueError("Passage outside candidates or duplicate unit ID")
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("Invalid passage source URL")
        seen.add(row["unit_id"])


def render_evidence(
    runner: ModuleType,
    tokenizer: Any,
    passages: Sequence[Mapping[str, str]],
) -> RenderedEvidence:
    """Reuse native token packing, retaining a per-unit post-render trace."""
    raw = [dict(row) for row in passages]
    if len(raw) > runner.PASSAGE_LIMIT:
        raise ValueError("Evidence exceeds native passage limit")
    text, selected = runner.evidence_text(tokenizer, raw)
    prefix = ""
    units: dict[str, str] = {}
    trace: list[dict[str, Any]] = []
    for i, item in enumerate(selected, start=1):
        incremental, _ = runner.evidence_text(tokenizer, raw[:i])
        span_prefix = (prefix + "\n" if prefix else "") + f"[{i}] "
        if not incremental.startswith(span_prefix) or item != raw[i - 1]:
            raise ValueError("Pinned renderer did not preserve its ordered prefix")
        rendered = incremental.removeprefix(span_prefix).replace("<image>", "[ảnh]")
        units[item["unit_id"]] = rendered
        normalized_original = item["text"].replace("<image>", "[ảnh]")
        trace.append(
            {
                "unit_id": item["unit_id"],
                "doc_id": item["doc_id"],
                "source_url": item["source_url"],
                "input_text_sha256": text_sha256(item["text"]),
                "rendered_text_sha256": text_sha256(rendered),
                "rendered_token_count": len(
                    tokenizer.encode(
                        f"[{i}] {rendered}",
                        add_special_tokens=False,
                    )
                ),
                "truncated": rendered != normalized_original,
            }
        )
        prefix = incremental
    if prefix != text:
        raise ValueError("Native evidence trace and rendered prompt disagree")
    rendered_text = text.replace("<image>", "[ảnh]")
    tokens = len(tokenizer.encode(rendered_text, add_special_tokens=False)) if text else 0
    if tokens > runner.EVIDENCE_TOKENS:
        raise ValueError("Native Pangea placeholder escaping exceeded evidence budget")
    return RenderedEvidence(text, selected, units, trace, tokens)


def verify_snapshot_path(snapshot: Path, revision: str) -> Path:
    """Require an existing, revision-labelled local HF snapshot directory."""
    snapshot = snapshot.resolve(strict=True)
    if not snapshot.is_dir() or snapshot.name != revision:
        raise ValueError(f"Unexpected local snapshot directory for revision {revision}")
    return snapshot


def load_offline_backend(
    backend: ModuleType,
    llava_path: Path,
    dtype: str,
    *,
    base_snapshot: Path | None = None,
    vision_snapshot: Path | None = None,
) -> tuple[Any, Any]:
    """Run the original Pangea loader with strictly local model resolution."""
    import huggingface_hub

    pinned = {
        backend.MODEL: (backend.MODEL_REV, base_snapshot),
        backend.VISION: (backend.VISION_REV, vision_snapshot),
    }
    snapshot_download = huggingface_hub.snapshot_download

    def local_snapshot(repo_id: str, *, revision: str, **kwargs: Any) -> str:
        if repo_id not in pinned or revision != pinned[repo_id][0]:
            raise ValueError(f"Unexpected download request by native loader: {repo_id}")
        path = pinned[repo_id][1]
        if path is None:
            kwargs["local_files_only"] = True
            path = Path(snapshot_download(repo_id, revision=revision, **kwargs))
        return str(verify_snapshot_path(path, revision))

    with _NATIVE_LOCK, patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}):
        current = sys.modules.get("llava")
        if current is not None:
            source = getattr(current, "__file__", None)
            if not source or not Path(source).resolve().is_relative_to(llava_path.resolve()):
                raise ValueError("Another LLaVA checkout is already loaded in this process")
        with patch.object(huggingface_hub, "snapshot_download", local_snapshot):
            return backend.load_backend(llava_path, dtype)


def verify_loaded_adapter(model: Any, path: Path, trainable: bool = True) -> dict[str, int]:
    """Verify PEFT state against parent safetensors and the permitted update set."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    weights = path / "adapter_model.safetensors" if path.is_dir() else path
    expected = load_file(str(weights))
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    if not expected or set(expected) != set(actual):
        raise ValueError("Parent adapter tensor keys disagree after load")
    for name, tensor in expected.items():
        loaded = actual[name].detach().cpu()
        if (
            loaded.shape != tensor.shape
            or not torch.isfinite(loaded).all().item()
            or not torch.equal(loaded, tensor.to(loaded.dtype))
        ):
            raise ValueError(f"Loaded parent adapter tensor differs: {name}")
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    keys = {_TENSOR_NAME.sub(r"\1", name) for name in parameters}
    if (trainable and (len(keys) != len(parameters) or keys != set(expected))) or (
        not trainable and parameters
    ):
        raise ValueError("Trainability differs from the approved parent LoRA topology")
    return {
        "tensors": len(expected),
        "trainable_parameters": sum(p.numel() for p in parameters.values()),
    }
