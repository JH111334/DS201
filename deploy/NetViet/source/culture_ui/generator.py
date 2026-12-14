"""Sinh câu trả lời bằng CulturalPangea và ba LoRA đã xác minh."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from PIL import Image, ImageOps

from ds201_temporal_learning.ServiceAdapters import pangea_continuation as native

P1 = (
    "Trả lời ngắn gọn bằng tiếng Việt. Dựa vào ảnh để xác định đối tượng và đặc điểm "
    "quan sát được. Chỉ dùng trích đoạn làm dữ liệu tham khảo khi đoạn nói đúng đối tượng "
    "và hỗ trợ thông tin được hỏi. Bỏ qua đoạn lệch đối tượng, lệch thuộc tính hoặc mâu "
    "thuẫn với căn cứ rõ ràng. Khi trích đoạn thiếu hoặc không hữu ích, dùng ảnh và kiến "
    "thức sẵn có nếu đủ căn cứ. Nếu vẫn thiếu thông tin, trả lời: Chưa đủ thông tin. "
    "Chỉ ghi câu trả lời."
)
INVENTORY = {
    "base": "3f9f90b79d2c5998737c1beb4efd0eeb88393982cc3f8b289188ec4383b01378",
    "vision": "730fc5677ce7438c9bc8f33dcf82760000b714ac3b1b4a7494bfe3da7b1443c6",
}
ADAPTERS = {
    "adapter": "869d994ebdbb9714faab687e955b72a6df7e5cd553db1bbe3fd5f787f3ff3193",
    "rag_adapter": "ec1115365465c378e71eb689824682cc0365def2d0be4ba4c4ca3114129becf9",
}
CONFIG = "6e8c2b712c1362291be27c3e4aea62a07850d29152a7f3025dba19acdbcbda99"


def _snapshot(root: Path, name: str, revision: str) -> Path:
    """Đối chiếu từng tệp với danh mục đã khóa của Full Test."""
    inventory = root / f"{name}-inventory.json"
    if native.file_sha256(inventory) != INVENTORY[name]:
        raise ValueError(f"Danh mục {name} sai phiên bản")
    directory = native.verify_snapshot_path(root / name / revision, revision)
    expected = json.loads(inventory.read_bytes())["files"]
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if not actual or actual != set(expected):
        raise ValueError(f"Tệp trong bộ {name} không khớp danh mục")
    for item in actual:
        if native.file_sha256(directory / item) != expected[item]:
            raise ValueError(f"Sai mã băm trong bộ {name}")
    return directory


def _verify_rag(model: Any, path: Path, name: str = "rag") -> None:
    """Kiểm tra tensor của LoRA thứ hai theo đúng tên PEFT."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    expected = load_file(str(path / "adapter_model.safetensors"))
    actual = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
    if not expected or expected.keys() != actual.keys():
        raise ValueError("Khóa tensor của RAG-aware LoRA không khớp")
    for name, tensor in expected.items():
        value = actual[name].detach().cpu()
        if not torch.isfinite(value).all().item() or value.dtype != tensor.dtype or not torch.equal(value, tensor):
            raise ValueError("Tensor RAG-aware LoRA không khớp trọng số gốc")


def _check_files(root: Path, name: str) -> None:
    """Khóa cấu hình và trọng số trước khi đọc adapter."""
    if native.file_sha256(root / name / "adapter_model.safetensors") != ADAPTERS[name]:
        raise ValueError(f"Trọng số {name} không khớp")
    if native.file_sha256(root / name / "adapter_config.json") != CONFIG:
        raise ValueError(f"Cấu hình {name} không khớp")


def _attach_rag(model: Any, root: Path, name: str = "rag") -> None:
    """Cấp phát LoRA FP32 trước khi chép trọng số vào mô hình nền FP16."""
    from copy import deepcopy

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    _check_files(root, "rag_adapter")
    path = root / "rag_adapter"
    # Các cấu hình khớp r, alpha và các lớp đích. PEFT tạo lớp thứ hai theo dtype của lớp nền.
    model.add_adapter(name, deepcopy(model.peft_config["default"]))
    for key, module in model.named_modules():
        if key.endswith((f".lora_A.{name}", f".lora_B.{name}")):
            module.float()
    weights = load_file(str(path / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, weights, adapter_name=name)
    _verify_rag(model, path, name)


@dataclass(frozen=True)
class _Runtime:
    """Giữ một mô hình duy nhất trên GPU cho bốn chế độ."""

    runner: Any
    processor: Any
    model: Any
    closed_prompt: str
    inference_mode: Any


def _load(root: Path) -> _Runtime:
    """Nạp ngoại tuyến, chỉ đưa mô hình vào bộ nhớ đệm sau khi xác minh."""
    import torch
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA để sinh câu trả lời trực tiếp")
    runner, backend, _ = native.native_modules()
    _check_files(root, "adapter")
    base, processor = native.load_offline_backend(
        backend,
        root / "llava-source",
        "float16",
        base_snapshot=_snapshot(root, "base", backend.MODEL_REV),
        vision_snapshot=_snapshot(root, "vision", backend.VISION_REV),
    )
    model = PeftModel.from_pretrained(
        base, str(root / "adapter"), is_trainable=False, local_files_only=True
    )
    native.verify_loaded_adapter(model, root / "adapter", trainable=False)
    return _Runtime(runner, processor, model.eval(), runner.PROMPT, torch.inference_mode)


def _passages(mode: str, rows: list[dict]) -> list[dict]:
    """Giữ tối đa bốn đoạn theo đúng thứ hạng và loại siêu dữ liệu thừa."""
    if mode == "closed":
        return []
    if mode not in {"b1", "b2", "b3"}:
        raise ValueError("Chế độ trả lời không hợp lệ")
    if not rows:
        raise ValueError("Chưa có bằng chứng truy xuất cho chế độ này")
    packet = [
        {key: row.get(key) for key in ("doc_id", "unit_id", "source_url", "text")}
        for row in rows[:4]
    ]
    native.validate_packet(list(dict.fromkeys(row["doc_id"] for row in packet)), packet)
    return packet


class Generator:
    """Chuyển LoRA theo yêu cầu và cô lập các yêu cầu đồng thời."""

    def __init__(self, root: Path) -> None:
        """Nhận thư mục đầu vào đã chuẩn bị và trì hoãn khởi tạo CUDA."""
        self.root = Path(root)
        self._lock = RLock()
        self._runtime: _Runtime | None = None

    def warmup(self) -> None:
        """Xác minh và nạp Pangea trong khi tiến trình riêng nạp bộ truy xuất."""
        with self._lock:
            if self._runtime is None:
                self._runtime = _load(self.root)

    def answer(self, mode: str, image: Image.Image, question: str, passages: list[dict]) -> str:
        """Sinh duy nhất một đáp án với prompt và bộ giải mã tương ứng."""
        native.check_model_text(question, "question")
        rows = _passages(mode, passages)
        with self._lock:
            self.warmup()
            runtime = self._runtime
            prompt = runtime.closed_prompt if mode == "closed" else P1
            adapter = "default" if mode == "closed" else "rag"
            try:
                if adapter != "default" and adapter not in runtime.model.peft_config:
                    _attach_rag(runtime.model, self.root, adapter)
                runtime.model.set_adapter(adapter)
                runtime.model.requires_grad_(False).eval()
                if runtime.model.active_adapter != adapter:
                    raise RuntimeError("Mô hình chưa chuyển đúng LoRA")
                with native.native_prompt(runtime.runner, prompt), runtime.inference_mode():
                    rendered = native.render_evidence(
                        runtime.runner, runtime.processor.tokenizer, rows
                    )
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    text, _ = runtime.processor.generate(runtime.model, question, rgb, rendered.text, 128)
                    return text.strip() or "Chưa đủ thông tin."
            except Exception:
                self._runtime = None
                raise
