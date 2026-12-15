"""Giải mã chung nhiều câu sau khi ghép ảnh với prompt theo LLaVA."""
import gc
import hashlib
import json
import time


def trim(sequence, eos, pad):
    """Giữ EOS đầu tiên, loại phần padding do các câu khác còn sinh."""
    for i, token in enumerate(sequence):
        if token in eos:
            if any(t != pad for t in sequence[i+1:]):
                raise ValueError("Token khác padding sau EOS")
            return sequence[:i+1]
    if len(sequence) != 128:
        raise ValueError("Kết thúc sớm khi chưa có EOS")
    return sequence


def prepare(model, processor, runner, root, question, packet):
    from ds201_temporal_learning.ServiceAdapters.pangea_continuation import (
        check_model_text, render_evidence, validate_packet,
    )
    check_model_text(question["question"], "question")
    validate_packet(packet["candidate_doc_ids"], packet["passages"])
    evidence = render_evidence(runner, processor.tokenizer, packet["passages"])
    image = runner.open_image(root, question)
    item = processor.inputs(question["question"], image, evidence.text)
    device = model.get_input_embeddings().weight.device
    images = item["images"]
    pixels = [x.to(device) for x in images] if isinstance(images, list) else images.to(device)
    packed = model.prepare_inputs_labels_for_multimodal(
        item["input_ids"].to(device), None, item["attention_mask"].to(device),
        None, None, pixels, ["image"], image_sizes=item["image_sizes"],
    )
    embed = packed[4]
    if embed.ndim != 3 or embed.shape[0] != 1 or not embed.shape[1]:
        raise ValueError("Embedding ảnh và văn bản không hợp lệ")
    record = dict(
        candidate_doc_ids=packet["candidate_doc_ids"],
        input_unit_ids=[p["unit_id"] for p in evidence.passages],
        input_sources=[p["source_url"] for p in evidence.passages],
        evidence_tokens=evidence.evidence_token_count, evidence_trace=evidence.trace,
        rendered_evidence_sha256=hashlib.sha256(evidence.text.replace("<image>", "[ảnh]").encode()).hexdigest(),
    )
    return embed[0], record


def last_position(module, args):
    """Chỉ chiếu vị trí cuối của mỗi câu sang từ vựng khi sinh greedy."""
    return (args[0][:, -1:, :], *args[1:])


def decode(model, embeddings):
    import torch
    if len(embeddings) not in (2, 16, 32):
        raise ValueError("Batch ngoài phạm vi 32, 16 và tail 2")
    lengths = [len(e) for e in embeddings]
    data = torch.nn.utils.rnn.pad_sequence(embeddings, batch_first=True, padding_side="left")
    cols = torch.arange(data.shape[1], device=data.device)
    mask = (cols[None, :] >= data.shape[1]-torch.tensor(lengths, device=data.device)[:, None]).long()
    config = model.generation_config
    ids = config.eos_token_id
    stop = ids if isinstance(ids, list) else [ids]
    if not stop or None in stop:
        raise ValueError("Thiếu EOS của CulturalPangea")
    pad = config.pad_token_id if config.pad_token_id is not None else stop[0]
    handle = model.lm_head.register_forward_pre_hook(last_position)
    try:
        from transformers.generation.utils import GenerationMixin
        tokens = GenerationMixin.generate(
            model, inputs_embeds=data, attention_mask=mask, do_sample=False, num_beams=1,
            max_new_tokens=128, use_cache=True, pad_token_id=pad,
        )
    finally:
        handle.remove()
    if tokens.ndim != 2 or tokens.shape[0] != len(embeddings) or not 0 < tokens.shape[1] <= 128:
        raise ValueError("Sai số chuỗi hoặc độ dài sinh")
    return [trim(seq, set(stop), pad) for seq in tokens.tolist()]


class BatchDecoder:
    def __init__(self):
        self.width = 32
        self.oom_count = 0

    def emit(self, batch, model, processor, runner, *, root, questions, packets):
        import torch
        if len(batch) not in (2, 16, 32):
            raise ValueError("Unsupported batch width")
        def run(part):
            with torch.inference_mode():
                items = [prepare(model, processor, runner, root, questions[i], packets[i]) for i in part]
                sequences = decode(model, [e for e, _ in items])
            return self.records(part, processor, items, sequences, start)
        start = time.monotonic()
        if len(batch) < 32:
            return run(batch)
        if self.width == 32:
            try:
                return run(batch)
            except torch.cuda.OutOfMemoryError:
                self.width = 16
                self.oom_count += 1
            gc.collect()
            torch.cuda.empty_cache()
        first = run(batch[:16])
        start = time.monotonic()
        return first + run(batch[16:])

    @staticmethod
    def records(batch, processor, items, sequences, start):
        predictions = processor.tokenizer.batch_decode(sequences, skip_special_tokens=True)
        wall_ms = (time.monotonic()-start)*1000
        rows = []
        for qid, (_, row), tokens, text in zip(batch, items, sequences, predictions, strict=True):
            prediction = text.strip()
            row.update(query_id=qid, prediction=prediction, generated_tokens=len(tokens),
                       abstained=not prediction or prediction.rstrip(".!?…").casefold()=="chưa đủ thông tin",
                       latency_ms=round(wall_ms, 2), group_size=len(batch), decode_batch_size=len(batch),
                       token_ids_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
            rows.append(row)
        return rows
