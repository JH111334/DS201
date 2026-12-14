"""Truy xuất trực tiếp từ ảnh, Q3 seed 42 và JinaCLIP v2."""
import hashlib
import io
import base64
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image

BLIP = "520bf73fd0ef6ccce791cd3f06908040aef2d8cc"
PINS = {
    "weights.pt": "a1df1098594902ba5e979b01b6e33dae00ff6eae91ad960f4404fa9e5fdaad50",
    "q3.npy": "1c6fe638a7bab0d97fe31f3220e019a7fdb0bbc671c8ecaac63daa2bfe362f00",
    "config.json": "26d21a304fdea8fada88e7c6b7c7fef15c902c690bfb0fa47f60bdb61c68307a",
    "bpe.codes": "9dfe53fb8abbddd3387da99641c36e00bee757a3679aad9cf0a7cdc4b30f6ef8",
    "vocab.txt": "dffd7543c401fb6567253ae7c3313004532c33d062525250049c616544bad777",
    "pytorch_model.bin": "7ba09eb4c244a5b3a49ad76d52d129ac085b61f5c6287de7f99508b02be589f9",
}


def fuse(fusion: Any, q3: list, jina: list) -> list:
    """Áp dụng 14C trước bước gom đoạn."""
    return fusion.reciprocal_rank_fusion(
        [q3[:50], jina[:50]], weights=[0.55, 0.45], rrf_k=60, top_k=20
    )


class ViQM:
    """Dùng chung chỉ mục Jina và thứ tự corpus với H1."""

    def __init__(self, root: Path, core: Any, rows: int) -> None:
        import torch

        path = root / "viqm"
        for name, digest in PINS.items():
            with (path / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError("Sai tệp Q3 " + name)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Q3 cần GPU hỗ trợ BF16")
        with patch.object(core, "BLIP2_REPO", str(root / "blip" / BLIP)), patch.object(
            core, "PHOBERT_REPO", str(path)
        ):
            enc = core.ViQMEncoderWrapper("Q3-ViQM-R8-PhoBERT", lambda _: None)
        weights = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        core.restore_trainable_weights(enc.model, weights)
        enc.model.requires_grad_(False).eval()
        self.encoder = enc
        array = np.load(path / "q3.npy", allow_pickle=False)
        if array.shape != (rows, 256) or not np.isfinite(array).all():
            raise ValueError("Chỉ mục Q3 sai cấu trúc")
        self.index = torch.from_numpy(array).to("cuda:0", dtype=torch.float32)

    def scores(self, request: dict) -> Any:
        import torch

        query = request["query"]
        key = query["image_sha256"]
        enc = self.encoder
        if key not in enc.vision_cache:
            enc.vision_cache.clear()
        with Image.open(io.BytesIO(base64.b64decode(request["q3_image"]))) as im:
            image = im.convert("RGB")
        with patch.object(enc, "read_image", lambda _: image):
            vector = enc.encode([dict(query, image=key)], "query", batch=1)
        if vector.shape != (1, 256) or not np.isfinite(vector).all():
            raise ValueError("Vector Q3 không hợp lệ")
        return torch.as_tensor(vector, dtype=torch.float32, device=self.index.device) @ self.index.T
