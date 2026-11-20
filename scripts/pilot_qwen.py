"""Run cached Qwen2.5-VL on an unpacked A2 pilot with optional BM25 evidence."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import torch
import transformers
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT = ("Trả lời câu hỏi về ảnh bằng tiếng Việt, dùng câu ngắn nhất đủ ý. "
          "Có thể tham khảo các trích đoạn nếu chúng liên quan. "
          "Nếu thiếu thông tin để trả lời, chỉ ghi CHƯA ĐỦ THÔNG TIN.")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="Pinned local HF snapshot")
    p.add_argument("--candidates", type=Path)
    p.add_argument("--out", type=Path, required=True, help="Directory dedicated to this single run")
    p.add_argument("--limit", type=int, help="Process only the first N queries; omit to resume all")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    qfile = args.inference / "queries.jsonl"
    queries = [json.loads(line) for line in qfile.read_text(encoding="utf8").splitlines()]
    ids = [q["query_id"] for q in queries]
    if len(set(ids)) != len(ids) or not ids:
        p.error("Expected unique nonempty query set")
    candidates = {}
    if args.candidates:
        for line in args.candidates.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["query_id"] in candidates:
                p.error("Duplicate candidate query")
            candidates[row["query_id"]] = row["candidates"]
        if set(candidates) != set(ids):
            p.error("Candidates must cover exactly the provided queries")
    if args.limit is not None and not 1 <= args.limit <= len(ids):
        p.error("--limit outside query range")
    config = dict(model_snapshot=args.model.name, torch=str(torch.__version__), transformers=transformers.__version__,
                  device=args.device, dtype="float16", max_visual_tokens=192, max_new_tokens=32,
                  passages=3, chars_per_passage=400, greedy=True, cpu_threads=6, prompt=PROMPT,
                  queries_sha256=digest(qfile), candidates_sha256=digest(args.candidates) if args.candidates else None,
                  runner_sha256=digest(Path(__file__)))
    args.out.mkdir(parents=True, exist_ok=True)
    records = args.out / "rows"
    records.mkdir(exist_ok=True)
    conf_path = args.out / "config.json"
    if conf_path.exists():
        if json.loads(conf_path.read_bytes()) != config:
            p.error("Resume configuration differs; choose a fresh --out")
    else:
        with conf_path.open("x", encoding="utf8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
    torch.set_num_threads(config["cpu_threads"])
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False,
                                             max_pixels=192 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True,
        attn_implementation="sdpa").to(args.device).eval()
    output = []
    for i, q in enumerate(queries[:args.limit]):
        qid = q["query_id"]
        dest = records / (hashlib.sha256(qid.encode()).hexdigest() + ".json")
        if dest.exists():
            row = json.loads(dest.read_bytes())
            if row["query_id"] != qid:
                raise ValueError("Stored query identity mismatch")
            output.append(row)
            continue
        started = time.perf_counter()
        passages = candidates.get(qid, [])[:config["passages"]]
        excerpts = "\n".join(f"{r['title']} — {r['text'][:config['chars_per_passage']]}" for r in passages)
        prompt = f"{PROMPT}\nTrích đoạn:\n{excerpts}\nCâu hỏi: {q['question']}"
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        template = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        image_path = args.inference / q["image_path"]
        if digest(image_path) != image_path.stem:
            raise ValueError("Unexpected pilot image checksum")
        with Image.open(image_path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        inputs = processor(text=[template], images=[image], return_tensors="pt").to(args.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=config["max_new_tokens"], do_sample=False)
        generated = generated[:, inputs["input_ids"].shape[1]:]
        pred = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        row = dict(query_id=qid, prediction=pred, abstained=not pred or pred.rstrip(".!").casefold()=="chưa đủ thông tin",
                   latency_ms=round((time.perf_counter()-started)*1000, 1),
                   input_unit_ids=[r["unit_id"] for r in passages], generated_tokens=generated.shape[1])
        scratch = dest.with_suffix(".partial")
        scratch.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
        scratch.replace(dest)
        output.append(row)
        print(f"{i+1}/{len(ids)}  {row['latency_ms']/1000:.1f}s", flush=True)
    if len(output) == len(ids):
        pred_file = args.out / "predictions.jsonl"
        pending = pred_file.with_suffix(".partial")
        pending.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output), encoding="utf8")
        pending.replace(pred_file)


if __name__ == "__main__":
    main()
