"""Opt-in PEFT continuation and a native two-update CUDA canary."""

from __future__ import annotations

import json
from math import isfinite
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pangea_continuation import (
    file_sha256,
    load_offline_backend,
    native_modules,
    native_prompt,
    render_evidence,
    verify_loaded_adapter,
)
from .pangea_release import Release, TrainInputs, current_cuda_version, object_json


@dataclass(frozen=True)
class Deadline:
    expires: float

    def check(self) -> None:
        if time.monotonic() >= self.expires:
            raise RuntimeError("Run reached its approved wall-clock quota")


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically write an artifact in the caller's already checked namespace."""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(pending, path)


def validate_labels(prefix: dict[str, Any], inputs: dict[str, Any], answer_tokens: Any) -> None:
    """Check padded and image positions carry no supervised loss."""
    import torch

    p_ids = prefix["input_ids"]
    ids, labels, mask = (inputs[key] for key in ("input_ids", "labels", "attention_mask"))
    boundary = p_ids.shape[1]
    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or mask.shape != ids.shape
        or labels.shape != ids.shape
        or answer_tokens.ndim != 2
        or answer_tokens.shape[0] != 1
        or answer_tokens.shape[1] < 2
        or not torch.equal(ids[:, :boundary], p_ids)
        or not torch.equal(ids[:, boundary:], answer_tokens)
        or not torch.equal(mask[:, :boundary], prefix["attention_mask"])
        or not (labels[:, :boundary] == -100).all().item()
        or not (labels[ids < 0] == -100).all().item()
        or not (labels[mask == 0] == -100).all().item()
        or not torch.equal(labels[labels != -100], answer_tokens.reshape(-1))
    ):
        raise ValueError("Native Pangea prompt/image/padding mask or answer boundary is invalid")


@dataclass
class EvidenceCollator:
    """Single-example native Pangea batch contract used by both B and C."""

    processor: Any
    runner: Any
    dataset: Path
    prompt: str
    closed: bool

    def inputs(self, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
        import torch

        image = self.runner.open_image(self.dataset, row)
        rendered = render_evidence(
            self.runner,
            self.processor.tokenizer,
            [] if self.closed else row["passages"],
        )
        if not self.closed and (
            [p["unit_id"] for p in rendered.passages] != [p["unit_id"] for p in row["passages"]]
            or rendered.evidence_token_count != row["evidence_token_count"]
            or [unit["rendered_text_sha256"] for unit in rendered.trace]
            != row["reviewed_rendered_sha256"]
        ):
            raise ValueError(
                "Actual post-render evidence IDs or token count differ from reviewed row"
            )
        with native_prompt(self.runner, self.prompt):
            prefix = self.processor.inputs(row["question"], image, rendered.text)
            batch = self.processor.inputs(
                row["question"], image, rendered.text, answer=row["answer"]
            )
        answer = self.processor.tokenizer.encode(
            row["answer"] + "<|im_end|>",
            add_special_tokens=False,
            return_tensors="pt",
        )
        validate_labels(prefix, batch, answer)
        images = batch["images"] if isinstance(batch["images"], list) else [batch["images"]]
        if any(not torch.isfinite(pixels).all().item() for pixels in images):
            raise ValueError("Native image processor returned nonfinite pixels")
        return prefix, batch, rendered.text

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if len(rows) != 1:
            raise ValueError("Native CulturalPangea expects microbatch size 1")
        return self.inputs(rows[0])[1]


def _gpu_identity(release: Release, data: TrainInputs) -> dict[str, Any]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Native VCVQA loader is scoped to one CUDA device")
    cuda = current_cuda_version()
    if cuda != release.value["cuda_version"]:
        raise ValueError("CUDA build differs from the authorized runtime")
    result = {**data.identity, "cuda": cuda}
    if release.protocol["continuation_proposal"].get("v3_pilot") is not None:
        from .wiki1421_device import require_rtx_pro_6000

        result["accelerator"] = require_rtx_pro_6000()
    return result


def _load_base(data: TrainInputs) -> tuple[Any, Any, Any]:
    runner, backend, _ = native_modules()
    model, processor = load_offline_backend(
        backend,
        data.llava_source,
        "bfloat16",
        base_snapshot=data.model_snapshot,
        vision_snapshot=data.vision_snapshot,
    )
    return model, processor, runner


def _add_parent(base: Any, parent: Path, *, trainable: bool) -> tuple[Any, dict[str, int]]:
    from peft import PeftModel

    model = PeftModel.from_pretrained(
        base,
        str(parent),
        is_trainable=trainable,
        local_files_only=True,
    )
    return model, verify_loaded_adapter(model, parent / "adapter_model.safetensors", trainable)


def _move_batch(values: dict[str, Any], device: Any) -> dict[str, Any]:
    return {
        key: value
        if key == "image_sizes"
        else ([x.to(device) for x in value] if isinstance(value, list) else value.to(device))
        for key, value in values.items()
    }


def _fingerprint(trainable: bool, model: Any) -> dict[str, tuple[int, ...]]:
    # Native optimizers use in-place PyTorch updates, which increment the versions.
    return {
        name: (p._version, p.data_ptr(), p.numel())
        for name, p in model.named_parameters()
        if p.requires_grad is trainable
    }


def _verify_expansion(model: Any, prefix: dict[str, Any], batch: dict[str, Any]) -> int:
    """Exercise the pinned LLaVA image expansion and compare supervised suffix."""
    import torch

    device = model.get_input_embeddings().weight.device
    p, b = _move_batch(prefix, device), _move_batch(batch, device)
    images = p["images"] if isinstance(p["images"], list) else [p["images"]]
    target_images = b["images"] if isinstance(b["images"], list) else [b["images"]]
    if (
        p["image_sizes"] != b["image_sizes"]
        or len(images) != len(target_images)
        or any(
            not torch.equal(left, right) for left, right in zip(images, target_images, strict=True)
        )
    ):
        raise ValueError("Native inference and training image tensors differ")
    with torch.no_grad():
        _, _, _, _, _, expanded = model.get_base_model().prepare_inputs_labels_for_multimodal(
            b["input_ids"],
            None,
            b["attention_mask"],
            None,
            b["labels"],
            b["images"],
            ["image"],
            b["image_sizes"],
        )
    supervised = b["labels"][b["labels"] != -100]
    if (
        expanded is None
        or not torch.equal(expanded[expanded != -100], supervised)
        or (not torch.equal(expanded[0, -supervised.numel() :], supervised))
    ):
        raise ValueError("LLaVA visual expansion removed or exposed answer-label positions")
    return int(supervised.numel())


def _predict(model: Any, collator: EvidenceCollator, row: dict[str, Any]) -> tuple[str, int]:
    _, _, evidence = collator.inputs(row)
    image = collator.runner.open_image(collator.dataset, row)
    with native_prompt(collator.runner, collator.prompt):
        return collator.processor.generate(
            model.eval(),
            row["question"],
            image,
            evidence,
            collator.runner.MAX_NEW_TOKENS,
        )


def _two_updates(
    model: Any,
    collator: EvidenceCollator,
    rows: list[dict[str, Any]],
    lr: float,
    deadline: Deadline,
) -> list[float]:
    import torch

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)
    first = [p.detach().cpu().clone() for p in parameters]
    frozen = _fingerprint(False, model)
    losses = []
    device = model.get_input_embeddings().weight.device
    model.train()
    model.config.use_cache = False
    for row in rows:
        deadline.check()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**_move_batch(collator([row]), device)).loss
        if not torch.isfinite(loss).item():
            raise ValueError("VQA loss is nonfinite")
        loss.backward()
        grads = [p.grad for p in parameters if p.grad is not None]
        if (
            not grads
            or not all(torch.isfinite(g).all().item() for g in grads)
            or not any(torch.count_nonzero(g).item() for g in grads)
            or any(p.grad is not None for p in model.parameters() if not p.requires_grad)
        ):
            raise ValueError("Unexpected missing, nonfinite or frozen-parameter gradients")
        optimizer.step()
        losses.append(float(loss.detach().item()))
    if _fingerprint(False, model) != frozen or all(
        torch.equal(old, p.detach().cpu()) for old, p in zip(first, parameters, strict=True)
    ):
        raise ValueError("Frozen parameter versions changed or LoRA delta is zero")
    return losses


def run_canary(
    release: Release, data: TrainInputs, arm: str, output: Path, deadline: Deadline
) -> None:
    """Check unchanged parent decode, native masking, update, save and reload."""
    import torch
    from transformers import set_seed

    identity = _gpu_identity(release, data)
    started = time.monotonic()
    indexed = {r["training_row_id"]: r for r in data.rows}
    ids = release.value["canary_training_row_ids"]
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError("Release four distinct canary training row IDs")
    rows = [indexed[row_id] for row_id in ids]
    if {r["variant"] for r in rows} != {"empty", "supporting", "mixed", "noisy"}:
        raise ValueError("Canary must cover all four reviewed variants")
    seed = release.protocol["continuation_proposal"]["seed"]
    set_seed(seed)
    deadline.check()
    torch.cuda.reset_peak_memory_stats()
    base, processor, runner = _load_base(data)
    deadline.check()
    collator = EvidenceCollator(processor, runner, data.dataset, release.prompt(), arm == "closed")
    model, _ = _add_parent(base, data.adapter, trainable=False)
    prediction = _predict(model, collator, rows[0])
    base = model.unload()
    del model
    work, topology = _add_parent(base, data.adapter, trainable=True)
    if _predict(work, collator, rows[0]) != prediction:
        raise ValueError("Zero-step native response parity failed")
    labels = [_verify_expansion(work, *collator.inputs(row)[:2]) for row in rows]
    deadline.check()
    losses = _two_updates(
        work,
        collator,
        rows[:2],
        release.protocol["continuation_proposal"]["learning_rate"],
        deadline,
    )
    updated_response = _predict(work, collator, rows[0])
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="pangea-canary-") as directory:
        work.save_pretrained(directory, safe_serialization=True)
        base = work.unload()
        del work
        reloaded, _ = _add_parent(base, Path(directory), trainable=False)
        if _predict(reloaded, collator, rows[0]) != updated_response:
            raise ValueError("Native save/reload parity failed")
    deadline.check()
    write_json(
        output,
        {
            "status": "GPU_CANARY_PASS",
            "identity": identity,
            "trainable": topology,
            "optimizer_updates": 2,
            "supervised_tokens": labels,
            "loss": losses,
            "frozen_parameter_check": "all_parameter_update_versions_and_gradients",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_elapsed_seconds": time.monotonic() - started,
        },
    )


_CHECKPOINT_FILES = {
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
}


def _checkpoint_fingerprints(path: Path) -> dict[str, str]:
    if not all((path / name).is_file() for name in _CHECKPOINT_FILES):
        raise ValueError(f"Checkpoint is incomplete: {path.name}")
    return {name: file_sha256(path / name) for name in sorted(_CHECKPOINT_FILES)}


def resume_checkpoint(root: Path, identity: dict[str, Any], enabled: bool) -> str | None:
    paths = sorted(root.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
    if not enabled and paths:
        raise ValueError("Existing checkpoints require explicit same-run --resume")
    if enabled and not paths:
        raise ValueError("No checkpoint is available to resume")
    if not paths:
        return None
    last = paths[-1]
    receipt = object_json(last / "continuation_checkpoint.json")
    step = int(last.name.split("-")[-1])
    if receipt != {"identity": identity, "step": step, "files": _checkpoint_fingerprints(last)}:
        raise ValueError("Resume config, cursor or checkpoint SHA-256 differs")
    if object_json(last / "trainer_state.json")["global_step"] != step:
        raise ValueError("Trainer cursor does not match checkpoint step")
    return str(last)


def _callbacks(deadline: Deadline, identity: dict[str, Any]) -> list[Any]:
    from transformers import TrainerCallback

    class ContinuationCallback(TrainerCallback):
        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            deadline.check()

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if state.global_step in (1, state.max_steps):
                control.should_save = True
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            write_json(
                path / "continuation_checkpoint.json",
                {
                    "identity": identity,
                    "step": state.global_step,
                    "files": _checkpoint_fingerprints(path),
                },
            )

    return [ContinuationCallback()]


def reviewed_step_log(history: list[dict[str, Any]], expected: int) -> list[dict[str, int | float]]:
    """Require a finite update witness at each frozen optimizer step."""
    keys = ("step", "loss", "grad_norm", "learning_rate")
    steps = [{key: item.get(key) for key in keys} for item in history if "loss" in item]
    if [step["step"] for step in steps] != list(range(1, expected + 1)):
        raise ValueError("Optimizer log does not cover every step in order")
    for step in steps:
        if not all(type(step[key]) in (float, int) and isfinite(step[key]) and step[key] >= 0 for key in keys):
            raise ValueError("Optimizer log contains an invalid loss, gradient or learning rate")
        if step["grad_norm"] == 0:
            raise ValueError("Optimizer log contains an update without a gradient")
    return steps


def _training_recipe(native: dict[str, Any], proposal: dict[str, Any], steps: int) -> dict[str, Any]:
    return {**native, "num_train_epochs": 1, "max_steps": steps,
            "gradient_accumulation_steps": proposal["effective_batch_size"], "learning_rate": proposal["learning_rate"],
            "seed": proposal["seed"], "data_seed": proposal["seed"], "logging_strategy": "steps", "logging_steps": 1,
            "logging_nan_inf_filter": False, "lr_scheduler_type": "linear", "warmup_steps": 0}


def _save_child(trainer: Any, output: Path, identity: dict[str, Any], data: TrainInputs,
                deadline: Deadline, topology: dict[str, int]) -> None:
    """Verify the actual reloaded child before publishing it atomically."""
    import torch
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory(dir=output, prefix="pangea-child-") as temp:
        pending = Path(temp) / "adapter"
        trainer.save_model(str(pending))
        reloaded, _ = _add_parent(trainer.model.unload(), pending, trainable=False)
        del reloaded
        deadline.check()
        parent_path = data.adapter / "adapter_model.safetensors"
        if file_sha256(parent_path) != identity["artifacts"]["parent_weights"]:
            raise ValueError("Parent adapter bytes changed during continuation")
        parent, child = load_file(str(parent_path)), load_file(str(pending / parent_path.name))
        if parent.keys() != child.keys() or all(torch.equal(value.to(child[key].dtype), child[key]) for key, value in parent.items()):
            raise ValueError("Final adapter topology differs or no LoRA tensor was updated")
        write_json(pending / "run_config.json", {**identity, "trainable": topology})
        pending.rename(output / "adapter")


def run_train(
    release: Release,
    data: TrainInputs,
    arm: str,
    output: Path,
    deadline: Deadline,
    *,
    resume: bool,
) -> None:
    """Train from the existing adapter with a fresh optimizer or exact resume."""
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    identity = _gpu_identity(release, data)
    canary = object_json(release.artifact("gpu_canary").path)
    if (
        canary.get("status") != "GPU_CANARY_PASS"
        or canary.get("identity") != identity
        or (canary.get("optimizer_updates") != 2)
    ):
        raise ValueError("Train requires an actual two-update native canary on these exact inputs")
    runner, _, _ = native_modules()
    proposal = release.protocol["continuation_proposal"]
    recipe = _training_recipe(runner.TRAIN, proposal, data.optimizer_steps)
    identity["training_arguments"] = recipe
    if output.exists() and not resume:
        raise ValueError("Use a fresh output directory for warm-start training")
    if resume and object_json(output / "run_config.json") != identity:
        raise ValueError("Requested resume differs from the existing run identity")
    cursor = resume_checkpoint(output / "checkpoints", identity, resume)
    if (output / "adapter").exists():
        raise ValueError("Completed child adapter already exists")
    output.mkdir(parents=True, exist_ok=resume)
    write_json(output / "run_config.json", identity)
    deadline.check()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    set_seed(proposal["seed"])
    base, processor, runner = _load_base(data)
    model, topology = _add_parent(base, data.adapter, trainable=True)
    frozen_before = _fingerprint(False, model)
    model.config.use_cache = False
    collator = EvidenceCollator(processor, runner, data.dataset, release.prompt(), arm == "closed")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=str(output / "checkpoints"), **recipe),
        train_dataset=data.rows,
        data_collator=collator,
        callbacks=_callbacks(deadline, identity),
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=cursor)
    deadline.check()
    if trainer.state.global_step != data.optimizer_steps:
        raise ValueError("Completed optimizer steps differ from frozen budget")
    updates = reviewed_step_log(trainer.state.log_history, data.optimizer_steps)
    if _fingerprint(False, model) != frozen_before:
        raise ValueError("A frozen parameter changed during continuation")
    _save_child(trainer, output, identity, data, deadline, topology)
    write_json(
        output / "train_receipt.json",
        {
            "status": "TRAINED",
            "identity": identity,
            "optimizer_updates": trainer.state.global_step,
            "optimizer_step_log": updates,
            "adapter_reload_verified": True,
            "child_adapter_sha256": file_sha256(output / "adapter" / "adapter_model.safetensors"),
            "gpu_elapsed_seconds_this_process": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
    )
