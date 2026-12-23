"""Run the complete VietCultureVQA split and train its generator adapter."""

from typing import Any
import argparse
from functools import partial
import importlib.metadata
import json
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from score_vqa import read_rows, sha256


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
QUESTION_COUNTS = {"train": 94_884, "validation": 20_343, "test": 20_418}
A2_HASHES = {
    "queries.jsonl": "2d90371b6126b667be4d0c0b7802b44e0ff2148432e801262fc578bf799e004f",
    "splits.json": "9304bc47bff028268c65abf20a5c68a897b2ffcb0e5f200ee666c695e74d098f",
}
PROMPT = "Trả lời ngắn gọn bằng tiếng Việt dựa trên ảnh và câu hỏi. Nếu thiếu thông tin, trả lời: Chưa đủ thông tin."
PASSAGE_LIMIT = 4
EVIDENCE_TOKENS = 1024
MAX_NEW_TOKENS = 128
MAX_PIXELS = 192 * 28 * 28
SHARD_SIZE = 32
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)")
TRAIN = dict(num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=16,
             learning_rate=1e-4, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
             bf16=True, seed=42, data_seed=42, save_strategy="steps", save_steps=50, save_total_limit=2,
             logging_steps=20, report_to="none", remove_unused_columns=False, label_names=["labels"])


def load_queries(directory, split):
    for name, digest in A2_HASHES.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Expected the full A2 package: wrong {name} checksum")
    splits = json.loads((directory / "splits.json").read_bytes())["query_ids"]
    if {name: len(ids) for name, ids in splits.items()} != QUESTION_COUNTS:
        raise ValueError("Full split counts disagree with A2")
    rows = read_rows(directory / "queries.jsonl")
    if len(rows) != sum(QUESTION_COUNTS.values()) or set(rows) != set().union(*splits.values()):
        raise ValueError("Queries and split membership disagree")
    return {qid: rows[qid] for qid in splits[split]}


def image_paths(queries, root):
    paths = {row["image_path"] for row in queries.values()}
    for value in sorted(paths):
        relative = PurePosixPath(value)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "images":
            raise ValueError(f"Unexpected image path: {value}")
        image = root / relative
        if not image.is_file():
            raise FileNotFoundError(f"Missing VietCultureVQA image: {image}")
        if image.stat().st_size <= 1024:
            with image.open("rb") as stream:
                header = stream.read(64)
            if not header or header.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"Expected image bytes, found an empty file or Git LFS pointer: {image}")
    return paths


def training_answers(path, ids):
    answers = read_rows(path)
    if answers.keys() != set(ids):
        raise ValueError("Supervision must cover exactly the original train split")
    if any(not isinstance(row["answer"], str) or not row["answer"].strip() for row in answers.values()):
        raise ValueError("Empty or invalid training answer")
    return answers


def load_evidence(path, ids):
    packets = read_rows(path)
    if packets.keys() != set(ids):
        raise ValueError("Evidence must cover exactly the requested split")
    for qid, packet in packets.items():
        docs = packet["candidate_doc_ids"]
        if not isinstance(docs, list) or any(not isinstance(doc, str) or not doc for doc in docs):
            raise ValueError(f"{qid}: invalid candidate document list")
        candidates = set(docs)
        passages = packet["passages"]
        if len(candidates) != len(docs) or not isinstance(passages, list) or len(passages) > PASSAGE_LIMIT:
            raise ValueError(f"{qid}: duplicate candidate or invalid passage count")
        unit_ids = set()
        for passage in passages:
            if passage["doc_id"] not in candidates:
                raise ValueError(f"{qid}: evidence outside candidate documents")
            for field in ("unit_id", "text", "source_url"):
                if not isinstance(passage[field], str) or not passage[field].strip():
                    raise ValueError(f"{qid}: missing evidence {field}")
            url = urlsplit(passage["source_url"])
            if url.scheme not in {"https", "http"} or not url.hostname or passage["unit_id"] in unit_ids:
                raise ValueError(f"{qid}: invalid source URL or duplicate evidence unit")
            unit_ids.add(passage["unit_id"])
    return packets


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", newline="\n", dir=path.parent,
                                     prefix=".write-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def record_config(path, config):
    serialized = json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        with path.open("x", encoding="utf8") as stream:
            stream.write(serialized)
    except FileExistsError:
        if json.loads(path.read_bytes()) != config:
            raise ValueError("Run configuration changed. Select a new output directory.") from None


def local_weights(path):
    files = sorted(list(path.glob("*.safetensors")) + list(path.glob("*.json")) + list(path.glob("*.jinja")))
    if not any(file.suffix == ".safetensors" for file in files):
        raise ValueError(f"Missing safetensors in {path}")
    return {file.name: sha256(file) for file in files}


def runtime_signature():
    return {name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate", "peft", "Pillow")}


def open_image(root, row):
    from PIL import Image, ImageOps

    with Image.open(root / row["image_path"]) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def question_text(question, evidence=""):
    prompt = PROMPT
    if evidence:
        prompt += f"\nTrích đoạn tham khảo:\n{evidence}"
    return f"{prompt}\nCâu hỏi: {question}"


def conversation(question, evidence=""):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question_text(question, evidence)}]}]


def encode(processor, texts, images):
    return processor(text=texts, images=images, padding=True, add_special_tokens=False, return_tensors="pt")


class TrainingCollator:
    def __init__(self, processor, dataset):
        self.processor = processor
        self.dataset = dataset

    def __call__(self, rows):
        images = [open_image(self.dataset, row) for row in rows]
        chats = [conversation(row["question"]) for row in rows]
        prompts = [self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) for chat in chats]
        texts = [self.processor.apply_chat_template(chat + [{"role": "assistant", "content": row["answer"]}],
                                                    tokenize=False, add_generation_prompt=False)
                 for chat, row in zip(chats, rows)]
        encoded = encode(self.processor, texts, images)
        prefixes = encode(self.processor, prompts, images)
        labels = encoded["input_ids"].clone()
        for i, count in enumerate(prefixes["attention_mask"].sum(dim=1).tolist()):
            if not labels[i, :count].equal(prefixes["input_ids"][i, :count]):
                raise ValueError("Multimodal training template does not preserve the prompt prefix")
            labels[i, :count] = -100
        labels[encoded["attention_mask"] == 0] = -100
        encoded["labels"] = labels
        return dict(encoded)


def evidence_text(tokenizer, passages):
    blocks, ids = [], []
    for item in passages:
        label = f"[{len(ids) + 1}] "
        block = label + item["text"]
        prefix = "\n".join(blocks + [""])
        if len(tokenizer.encode(prefix + block, add_special_tokens=False)) > EVIDENCE_TOKENS:
            remaining = EVIDENCE_TOKENS - len(tokenizer.encode(prefix + label, add_special_tokens=False))
            if remaining <= 0:
                break
            piece = tokenizer.encode(item["text"], add_special_tokens=False)[:remaining]
            block = label + tokenizer.decode(piece, skip_special_tokens=True).rstrip("\ufffd")
            while piece and len(tokenizer.encode(prefix + block, add_special_tokens=False)) > EVIDENCE_TOKENS:
                piece.pop()
                block = label + tokenizer.decode(piece, skip_special_tokens=True).rstrip("\ufffd")
            if not piece or not block.removeprefix(label).strip():
                break
        blocks.append(block)
        ids.append(item)
    return "\n".join(blocks), ids


def load_model(args, config):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime with CUDA")
    if config["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This run needs a GPU with native BF16 support")
    if config.get("generator") == "culturalpangea":
        from pangea import load_backend

        return load_backend(args.llava_source, config["dtype"])
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    source = args.model_dir or MODEL
    options = {"local_files_only": True} if args.model_dir else {"revision": REVISION}
    processor = AutoProcessor.from_pretrained(source, use_fast=False, max_pixels=MAX_PIXELS, **options)
    processor.tokenizer.padding_side = "right"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        source, torch_dtype=getattr(torch, config["dtype"]), attn_implementation="sdpa", **options)
    return model, processor


def _infer_group(*, args: argparse.Namespace, config: Any, group: Any, model: Any, packets: Any, processor: Any, queries: Any, torch: Any) -> Any:
    """Generate one shard in query order using the selected backend."""
    rows = []
    for qid in group:
        row = queries[qid]
        started = time.perf_counter()
        packet = packets.get(qid, {})
        evidence, selected = evidence_text(processor.tokenizer, packet.get("passages", []))
        image = open_image(args.dataset, row)
        with torch.inference_mode():
            if config["generator"] == "culturalpangea":
                prediction, generated = processor.generate(model, row["question"], image, evidence, MAX_NEW_TOKENS)
            else:
                prompt = processor.apply_chat_template(conversation(row["question"], evidence), tokenize=False,
                                                       add_generation_prompt=True)
                inputs = encode(processor, [prompt], [image]).to("cuda")
                output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
                continuation = output[:, inputs["input_ids"].shape[1]:]
                prediction = processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()
                generated = continuation.shape[1]
        rows.append(dict(query_id=qid, prediction=prediction,
                         abstained=not prediction or prediction.rstrip(".!?…").casefold() == "chưa đủ thông tin",
                         latency_ms=round((time.perf_counter() - started) * 1000, 1),
                         candidate_doc_ids=packet.get("candidate_doc_ids", []),
                         input_unit_ids=[item["unit_id"] for item in selected],
                         input_sources=[item["source_url"] for item in selected], generated_tokens=generated))
    return rows


def infer(args, queries, packets, config, shard_dir):
    import torch
    from peft import PeftModel

    model = processor = None
    ids = list(queries)
    shards = []
    for offset in range(0, len(ids), SHARD_SIZE):
        group = ids[offset:offset + SHARD_SIZE]
        destination = shard_dir / f"{offset:06d}.jsonl"
        if destination.exists():
            if list(read_rows(destination)) != group:
                raise ValueError(f"Incomplete or out-of-order shard: {destination}")
        else:
            if model is None:
                model, processor = load_model(args, config)
                if args.adapter:
                    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
                model = model.to("cuda").eval()
            rows = _infer_group(args=args, config=config, group=group, model=model, packets=packets, processor=processor, queries=queries, torch=torch)
            atomic_text(destination, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        shards.append(destination)
        print(f"{offset + len(group)}/{len(ids)}", flush=True)
    atomic_text(args.out / "predictions.jsonl", "".join(path.read_text(encoding="utf8") for path in shards))


def train(args, queries, answers, config):
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    adapter_directory = args.out / "adapter"
    if (adapter_directory / "run_config.json").is_file():
        if json.loads((adapter_directory / "run_config.json").read_bytes()) != config:
            raise ValueError("Existing adapter belongs to a different run")
        local_weights(adapter_directory)
        print(f"Already complete: {adapter_directory}")
        return
    set_seed(TRAIN["seed"])
    model, processor = load_model(args, config)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**config.get("lora", LORA)))
    model.print_trainable_parameters()
    dataset = [dict(row, answer=answers[qid]["answer"]) for qid, row in queries.items()]
    checkpoints = args.out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    use_pangea = config.get("generator") == "culturalpangea"
    collator = partial(processor.collate, args.dataset) if use_pangea else TrainingCollator(processor, args.dataset)
    trainer = Trainer(model=model, args=TrainingArguments(output_dir=str(checkpoints), **TRAIN),
                      train_dataset=dataset, data_collator=collator)
    if use_pangea:
        trainer.model_accepts_loss_kwargs = False
    required = {"adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt",
                "rng_state.pth", "trainer_state.json"}
    previous = [path for path in checkpoints.glob("checkpoint-*") if path.name[11:].isdigit()]
    complete = [path for path in previous if all((path / name).is_file() for name in required)]
    latest = max(complete, key=lambda path: int(path.name[11:]), default=None)
    trainer.train(resume_from_checkpoint=str(latest) if latest else None)
    with tempfile.TemporaryDirectory(dir=args.out, prefix="adapter-") as temp:
        pending = Path(temp) / "ready"
        trainer.save_model(str(pending))
        atomic_text(pending / "run_config.json", json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        pending.rename(adapter_directory)
    print(adapter_directory)


def _validate_action(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[Any, Any]:
    """Reject inconsistent tracks and split combinations before I/O."""
    training = args.action == "train-lora"
    split = args.split or ("train" if training else "test")
    if training and (split != "train" or args.adapter or args.track != "closed" or args.dtype == "float16"):
        parser.error("LoRA fits the original train split, in closed-book mode with BF16")
    if (args.track == "closed") == bool(args.evidence):
        parser.error("Give --evidence for ds201-flat or ds201-graph only")
    if args.paired_flat_evidence and args.track != "ds201-graph":
        parser.error("--paired-flat-evidence is for ds201-graph only")
    if args.action != "check" and args.out is None:
        parser.error("--out is required")
    if args.generator == "culturalpangea" and args.model_dir:
        parser.error("--model-dir is only supported for the Qwen backend")
    return training, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "train-lora"))
    parser.add_argument("--dataset", required=True, type=Path, help="VietCultureVQA root containing images/")
    parser.add_argument("--inference", type=Path, default=ROOT / "inference")
    parser.add_argument("--split", choices=QUESTION_COUNTS)
    parser.add_argument("--track", choices=("closed", "ds201-flat", "ds201-graph"), default="closed")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--paired-flat-evidence", type=Path, help="For Graph, verify ordered candidate IDs match Flat")
    parser.add_argument("--model-dir", type=Path, help="Compatible local Qwen2.5-VL snapshot; hashes recorded")
    parser.add_argument("--generator", choices=("qwen", "culturalpangea"), default="qwen")
    parser.add_argument("--llava-source", type=Path, default=ROOT / ".runtime" / "LLaVA-NeXT")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--train-answers", type=Path, default=ROOT / "training" / "train_answers.jsonl")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    training, split = _validate_action(args, parser)
    queries = load_queries(args.inference, split)
    images = image_paths(queries, args.dataset)
    packets = load_evidence(args.evidence, queries) if args.evidence else {}
    if args.paired_flat_evidence:
        flat = load_evidence(args.paired_flat_evidence, queries)
        different = sum(packets[qid]["candidate_doc_ids"] != flat[qid]["candidate_doc_ids"] for qid in queries)
        if different:
            raise ValueError(f"Graph and Flat candidate documents differ for {different} queries")
        print("Paired candidate document lists match", flush=True)
    print(f"{split}: {len(queries):,} questions, {len(images):,} images", flush=True)
    if args.action == "check":
        return

    if args.generator == "culturalpangea":
        from pangea import LORA_TARGETS, revision_signature

        model = revision_signature()
        backend_sha256 = sha256(ROOT / "pangea.py")
        lora = dict(LORA, target_modules=LORA_TARGETS)
    else:
        model = {"weights": local_weights(args.model_dir)} if args.model_dir else {"id": MODEL, "revision": REVISION}
        backend_sha256 = None
        lora = LORA
    config = dict(action=args.action, split=split, questions=len(queries), a2_hashes=A2_HASHES, track=args.track,
                  generator=args.generator, model=model, runtime=runtime_signature(),
                  dtype=args.dtype or ("bfloat16" if training else "float16"), backend_sha256=backend_sha256,
                  runner_sha256=sha256(Path(__file__)), dataset=str(args.dataset.resolve()),
                  max_pixels=MAX_PIXELS if args.generator == "qwen" else None,
                  prompt=PROMPT)
    args.out.mkdir(parents=True, exist_ok=True)
    if training:
        answers = training_answers(args.train_answers, queries)
        config.update(lora=lora, training=TRAIN, labels_sha256=sha256(args.train_answers))
        record_config(args.out / "config.json", config)
        train(args, queries, answers, config)
    else:
        config.update(evidence_sha256=sha256(args.evidence) if args.evidence else None, evidence_tokens=EVIDENCE_TOKENS,
                      paired_flat_evidence_sha256=sha256(args.paired_flat_evidence) if args.paired_flat_evidence else None,
                      max_new_tokens=MAX_NEW_TOKENS, shard_size=SHARD_SIZE)
        if args.adapter:
            base = json.loads((args.adapter / "run_config.json").read_bytes())["model"]
            if base != model:
                raise ValueError("Adapter was trained on different base weights")
            config["adapter"] = local_weights(args.adapter)
        record_config(args.out / "config.json", config)
        shards = args.out / "shards"
        shards.mkdir(exist_ok=True)
        infer(args, queries, packets, config, shards)


if __name__ == "__main__":
    main()
