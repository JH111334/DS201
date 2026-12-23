"""Validate the immutable inputs and explicit release of a Pangea run."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

from ..vqa.experiments import fingerprint
from .pangea_continuation import (
    NATIVE_PINS,
    check_model_text,
    file_sha256,
    native_modules,
    text_sha256,
    validate_packet,
    verify_snapshot_path,
)

JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonRecord = dict[str, JsonValue]

RELEASE_V1 = "ds201-pangea-continuation-release-v1"
_HASH = re.compile(r"[a-f0-9]{64}")
_PARENT_FILES = {
    "parent_config": "adapter_config.json",
    "parent_weights": "adapter_model.safetensors",
    "parent_run_config": "run_config.json",
}
_REFERENCE_PINS = {
    "queries": "queries_sha256",
    "splits": "splits_sha256",
    "train_answers": "train_answers_sha256",
    "parent_config": "adapter_config_sha256",
    "parent_weights": "adapter_model_sha256",
    "parent_run_config": "adapter_run_config_sha256",
}


def object_json(path: Path) -> JsonRecord:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def jsonl_rows(path: Path) -> list[JsonRecord]:
    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected non-empty JSONL records: {path.name}")
    return rows


@dataclass(frozen=True)
class ReleasedInput:
    path: Path
    sha256: str


@dataclass(frozen=True)
class Release:
    protocol: JsonRecord
    protocol_sha256: str
    value: JsonRecord
    root: Path

    def path(self, name: str) -> Path:
        return (self.root / self.value["paths"][name]).resolve(strict=True)

    def artifact(self, name: str) -> ReleasedInput:
        spec = self.value["artifacts"][name]
        path = (self.root / spec["path"]).resolve(strict=True)
        digest = spec["sha256"]
        expected = self.protocol.get(_REFERENCE_PINS.get(name, ""), digest)
        if not isinstance(digest, str) or not _HASH.fullmatch(digest) or digest != expected:
            raise ValueError(f"Artifact pin differs from the protocol: {name}")
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Artifact bytes do not match release SHA-256: {name}")
        return ReleasedInput(path, digest)

    def prompt(self) -> str:
        return self.protocol["prompt"][self.value["prompt_id"]]

    def approve(self, action: str) -> float:
        approval = self.value["approval"]
        if (
            not isinstance(approval.get("reviewer"), str)
            or not approval["reviewer"].strip()
            or action not in approval["approved_actions"]
        ):
            raise ValueError(f"No explicit release approval for {action}")
        if action == "trace":
            return 0.0
        seconds = approval["max_gpu_seconds"]
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or (not math.isfinite(seconds) or seconds <= 0)
        ):
            raise ValueError("Positive max_gpu_seconds required for GPU execution")
        return float(seconds)


def read_release(protocol_path: Path, release_path: Path) -> Release:
    spec = object_json(protocol_path)
    config = object_json(release_path)
    digest = file_sha256(protocol_path)
    if config.get("schema_version") != RELEASE_V1 or config.get("protocol_sha256") != digest:
        raise ValueError("Release schema or protocol SHA-256 is invalid")
    for module, key in (("run_vqa", "runner"), ("pangea", "backend"), ("score_vqa", "scorer")):
        if spec.get(f"{key}_sha256") != NATIVE_PINS[module]:
            raise ValueError(f"Unexpected {key} revision in the protocol")
    runner, backend, _ = native_modules()
    if spec["model"] != backend.revision_signature() or spec["prompt"]["p0"] != runner.PROMPT:
        raise ValueError("Protocol model or P0 does not match the pinned native source")
    if config.get("prompt_id") not in {"p0", "p1"}:
        raise ValueError("The release must select P0 or P1")
    check_model_text(spec["prompt"][config["prompt_id"]], "selected prompt")
    return Release(spec, digest, config, release_path.resolve().parent)


def snapshot_manifest(path: Path, manifest: Path) -> None:
    """Verify exact file names and digests in a locally provisioned snapshot."""
    recorded = object_json(manifest)["files"]
    present = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
    if not isinstance(recorded, dict) or not recorded or present != set(recorded):
        raise ValueError(f"Local snapshot file inventory changed: {path.name}")
    for name, digest in recorded.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not _HASH.fullmatch(digest):
            raise ValueError("Invalid snapshot manifest entry")
        if file_sha256(path.joinpath(*relative.parts)) != digest:
            raise ValueError(f"Local snapshot file checksum mismatch: {name}")


def validate_parent_config(
    adapter: Path, run: JsonRecord, backend: ModuleType
) -> JsonRecord:
    """Bind checkpoint architecture and task to the original Pangea Train run."""
    config = object_json(adapter)
    approved = run["lora"]
    if (
        run.get("model") != backend.revision_signature()
        or run.get("action") != "train-lora"
        or run.get("track") != "closed"
        or run.get("split") != "train"
        or run.get("questions") != 94_884
        or config.get("peft_type") != "LORA"
        or config.get("task_type") != "CAUSAL_LM"
        or config.get("target_modules") != backend.LORA_TARGETS
        or config.get("use_dora")
        or config.get("rank_pattern")
        or config.get("alpha_pattern")
        or config.get("modules_to_save")
        or any(config[key] != approved[key] for key in ("r", "lora_alpha", "lora_dropout", "bias"))
    ):
        raise ValueError("Adapter topology or historical parent run identity differs")
    return config


def validate_training_rows(
    entries: list[JsonRecord],
    queries: MappingLike,
    answers: MappingLike,
    dataset: Path,
    *,
    k: int,
    prompt_sha: str,
    renderer_sha: str,
) -> tuple[list[JsonRecord], dict[str, int]]:
    """Join canonical Train data while checking evidence, identity and image SHA."""
    by_image: dict[Path, str] = {}
    occurrences: Counter[str] = Counter()
    rows: list[JsonRecord] = []
    seen: set[str] = set()
    for entry in entries:
        qid, row_id = entry["query_id"], entry["training_row_id"]
        occurrences[qid] += 1
        if not row_id or row_id in seen or occurrences[qid] > 2 or qid not in queries:
            raise ValueError("Invalid, duplicate, excessive or non-Train row")
        seen.add(row_id)
        query = queries[qid]
        if entry["image_path"] != query["image_path"] or "answer" in entry:
            raise ValueError("Training row cannot override source image or answer")
        if entry["prompt_sha256"] != prompt_sha or entry["renderer_sha256"] != renderer_sha:
            raise ValueError("Training row prompt or native renderer changed since review")
        relative = PurePosixPath(query["image_path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("images",):
            raise ValueError("Unsafe canonical image path")
        image = dataset.joinpath(*relative.parts).resolve(strict=True)
        if not image.is_relative_to(dataset):
            raise ValueError("Canonical image resolves outside the frozen dataset")
        if image not in by_image:
            by_image[image] = file_sha256(image)
        if by_image[image] != entry["image_sha256"]:
            raise ValueError("Training image SHA-256 differs from the reviewed manifest")
        passages = entry["passages"]
        validate_packet(entry["candidate_doc_ids"], passages)
        variant = entry["variant"].casefold()
        if (
            variant not in {"empty", "supporting", "mixed", "noisy"}
            or (bool(passages) == (variant == "empty") or len(passages) > k)
            or (variant == "mixed" and len(passages) < 2)
        ):
            raise ValueError("Reviewed training variant is not compatible with frozen K")
        answer = answers[qid]["answer"]
        check_model_text(query["question"], "canonical question")
        check_model_text(answer, "canonical answer")
        rows.append({**entry, "question": query["question"], "answer": answer, "variant": variant})
    return rows, dict(Counter(row["variant"] for row in rows))


MappingLike = dict[str, JsonRecord]


@dataclass(frozen=True)
class TrainInputs:
    model_snapshot: Path
    vision_snapshot: Path
    llava_source: Path
    dataset: Path
    adapter: Path
    rows: list[JsonRecord]
    optimizer_steps: int
    identity: JsonRecord


def _checked_parent(backend: Any, files: Any) -> Any:
    """Verify the adapter layout and its training labels."""
    parent = files["parent_config"].path.parent
    if (
        any(files[key].path != parent / filename for key, filename in _PARENT_FILES.items())
        or ({p.name for p in parent.glob("*.safetensors")} != {"adapter_model.safetensors"})
        or (parent / "adapter_model.bin").exists()
    ):
        raise ValueError("The adapter directory does not hold exactly the pinned parent files")
    parent_config = object_json(files["parent_run_config"].path)
    validate_parent_config(files["parent_config"].path, parent_config, backend)
    if parent_config["labels_sha256"] != files["train_answers"].sha256:
        raise ValueError("Original Train labels differ from parent adapter training labels")
    return parent


def prepare_gpu_inputs(release: Release, arm: str) -> TrainInputs:
    """Read only approved local artifacts before importing a heavy runtime."""
    runner, backend, _ = native_modules()
    required = (
        *_REFERENCE_PINS,
        "training_rows",
        "train_manifest",
        "human_review",
        "render_trace",
        "h1_receipt",
        "prompt_selection",
        "diagnostics",
        "index_freeze",
        "base_snapshot",
        "vision_snapshot",
    )
    files = {name: release.artifact(name) for name in required}
    dataset, llava = release.path("dataset"), release.path("llava_source")
    base = verify_snapshot_path(release.path("model_snapshot"), backend.MODEL_REV)
    vision = verify_snapshot_path(release.path("vision_snapshot"), backend.VISION_REV)
    parent = _checked_parent(backend, files)
    inference = files["queries"].path.parent
    if (
        files["queries"].path.name != "queries.jsonl"
        or files["splits"].path != inference / "splits.json"
    ):
        raise ValueError("Use the native A2 queries.jsonl and splits.json in one directory")
    queries = runner.load_queries(inference, "train")
    answers = runner.training_answers(files["train_answers"].path, queries)
    rows, counts = _release_rows(release, files, queries, answers, dataset)
    runtime = runner.runtime_signature()
    if runtime != release.value["runtime"]:
        raise ValueError("Actual Python runtime package revisions differ from the release")
    snapshot_manifest(base, files["base_snapshot"].path)
    snapshot_manifest(vision, files["vision_snapshot"].path)
    steps = len(rows) // release.protocol["continuation_proposal"]["effective_batch_size"]
    identity = {
        "protocol_sha256": release.protocol_sha256,
        "source_sha256": _source_fingerprints(),
        "artifacts": {name: value.sha256 for name, value in files.items()},
        "arm": arm,
        "prompt_sha256": text_sha256(release.prompt()),
        "model": release.protocol["model"],
        "runtime": runtime,
        "optimizer_steps": steps,
        "rows": len(rows),
        "mixture": counts,
        "seed": release.protocol["continuation_proposal"]["seed"],
    }
    return TrainInputs(base, vision, llava, dataset, parent, rows, steps, identity)


def _source_fingerprints() -> dict[str, str]:
    files = [
        Path(__file__),
        Path(__file__).with_name("pangea_continuation.py"),
        Path(__file__).with_name("pangea_train.py"),
    ]
    return {path.name: file_sha256(path) for path in files}


def _frozen_training_spec(files: Any, release: Release) -> tuple[Any, Any, int, Any]:
    """Check all dependencies before reading training examples."""
    manifest = object_json(files["train_manifest"].path)
    human = object_json(files["human_review"].path)
    prompt = object_json(files["prompt_selection"].path)
    diagnostic = object_json(files["diagnostics"].path)
    index = object_json(files["index_freeze"].path)
    train_h1 = object_json(files["h1_receipt"].path)
    prompt_sha = text_sha256(release.prompt())
    k = release.value["k_star"]
    proposal = release.protocol["continuation_proposal"]
    index_keys = (
        "corpus_sha256",
        "index_sha256",
        "row_map_sha256",
        "filter_sha256",
        "encoder_revision",
    )
    index_identity = {key: index.get(key) for key in index_keys}
    train_h1_sha = manifest.get("input_sha256", {}).get("h1_receipt", "")
    locked = (
        manifest.get("schema_version") == "ds201-pangea-rag-training-v1"
        and manifest.get("status") == "DATASET_PREPARED"
        and manifest.get("training_rows_sha256") == files["training_rows"].sha256
        and manifest.get("prompt_sha256") == prompt_sha
        and manifest.get("renderer_sha256") == NATIVE_PINS["run_vqa"]
        and manifest.get("k") == k
        and manifest.get("selection_seed") == proposal["seed"]
        and not manifest.get("blockers")
        and human.get("schema_version") == "ds201-pangea-rag-human-review-v1"
        and human.get("status") == "PASS"
        and manifest.get("input_sha256", {}).get("review_receipt") == files["human_review"].sha256
        and manifest.get("input_sha256", {}).get("render_trace") == files["render_trace"].sha256
        and manifest.get("render_trace_sha256") == files["render_trace"].sha256
        and human.get("qrels_sha256") == manifest.get("qrels_sha256")
        and human.get("pool_sha256") == manifest.get("pool_sha256")
        and train_h1_sha == files["h1_receipt"].sha256
        and human.get("h1_receipt_sha256") == train_h1_sha
        and manifest.get("h1_index_identity") == index_identity
        and train_h1.get("status") == "RUN_COMPLETE"
        and train_h1.get("role") == "TRAIN_ELIGIBLE"
        and train_h1.get("index_identity") == index_identity
        and train_h1.get("artifacts_sha256", {}).get("evidence.jsonl")
        == manifest.get("pool_sha256")
        and prompt.get("status") == "PROMPT_FROZEN"
        and prompt.get("prompt_sha256") == prompt_sha
        and prompt.get("k_star") == k
        and prompt.get("selected_prompt") == release.value["prompt_id"].upper()
        and prompt.get("source", {}).get("index_identity_sha256") == fingerprint(index_identity)
        and diagnostic.get("status") == "UTILIZATION_FAILURE_CONFIRMED"
        and diagnostic.get("failure") in {"support_in_prompt_misused", "confirmed_noise_harm"}
        and diagnostic.get("prompt_selection_sha256") == files["prompt_selection"].sha256
        and index.get("status") == "FROZEN_INDEX_VERIFIED"
        and index.get("corpus_sha256") == release.protocol["corpus_sha256"]
        and all(
            _HASH.fullmatch(index.get(key, ""))
            for key in (
                "index_sha256",
                "row_map_sha256",
                "filter_sha256",
            )
        )
        and bool(index.get("encoder_revision"))
    )
    if not locked:
        raise ValueError(
            "Human review, evidence diagnosis, prompt, index or Train freeze is incomplete"
        )
    return manifest, prompt_sha, k, proposal


def _release_rows(
    release: Release,
    files: dict[str, ReleasedInput],
    queries: MappingLike,
    answers: MappingLike,
    dataset: Path,
) -> tuple[list[JsonRecord], dict[str, int]]:
    manifest, prompt_sha, k, proposal = _frozen_training_spec(files, release)
    entries = jsonl_rows(files["training_rows"].path)
    batch = proposal["effective_batch_size"]
    if not 2 <= k <= release.protocol["inference_reference"]["max_evidence_passages"] or (
        len(entries) % batch != 0
        or len(entries) > proposal["train_rows_max"]
        or len(entries) // batch > proposal["max_optimizer_steps"]
    ):
        raise ValueError("K or actual Train row/optimizer-step budget differs from the release")
    rows, counts = validate_training_rows(
        entries,
        queries,
        answers,
        dataset,
        k=k,
        prompt_sha=prompt_sha,
        renderer_sha=NATIVE_PINS["run_vqa"],
    )
    _bind_render_review(rows, files["render_trace"], prompt_sha)
    declared = {name.casefold(): count for name, count in manifest["counts"].items() if count}
    if manifest.get("rows") != len(rows) or declared != counts or not counts.get("mixed"):
        raise ValueError("Actual training mixture differs from the frozen manifest")
    return rows, counts


def _bind_render_review(
    rows: list[JsonRecord], artifact: ReleasedInput, prompt_sha: str
) -> None:
    reviewed = jsonl_rows(artifact.path)
    packets = {row["packet_id"]: row for row in reviewed}
    if len(packets) != len(reviewed):
        raise ValueError("Reviewed render trace has duplicate packet IDs")
    for row in rows:
        packet = packets[row["packet_id"]]
        rendered = packet["rendered_units"]
        if (
            row["render_trace_sha256"] != artifact.sha256
            or packet.get("status") != "REAL_TOKENIZER_PASS"
            or packet.get("query_id") != row["query_id"]
            or packet.get("prompt_sha256") != prompt_sha
            or packet.get("renderer_sha256") != NATIVE_PINS["run_vqa"]
            or packet.get("evidence_token_count") != row["evidence_token_count"]
            or len(rendered) != len(row["passages"])
        ):
            raise ValueError("Training row does not match the reviewed render trace")
        for reviewed_unit, passage in zip(rendered, row["passages"], strict=True):
            if (
                reviewed_unit["unit_id"] != passage["unit_id"]
                or reviewed_unit["input_text_sha256"] != text_sha256(passage["text"])
                or reviewed_unit["rendered_text_sha256"]
                != text_sha256(reviewed_unit["rendered_text"])
                or reviewed_unit["truncated"] is not False
            ):
                raise ValueError("Training passage differs from the untruncated reviewed unit")
        row["reviewed_rendered_sha256"] = [unit["rendered_text_sha256"] for unit in rendered]


def current_cuda_version() -> str:
    """Lazily check runtime support before any model allocation."""
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("CulturalPangea continuation requires native BF16 CUDA")
    return str(torch.version.cuda)


def tokenizer_version() -> str:
    return version("transformers")
