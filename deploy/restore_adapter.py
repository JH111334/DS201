"""Restore a verified LoRA state dict to a local PEFT directory."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent
BEST = ROOT / "best"


def restore(name: str, spec: dict) -> Path:
    source = BEST / f"{name}.pt"
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["pt_sha256"]:
            raise ValueError(f"Checksum mismatch for {source.name}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if len(state) != spec["tensors"] or not all(
        isinstance(v, torch.Tensor) and ".lora_" in k and torch.isfinite(v).all()
        for k, v in state.items()
    ):
        raise ValueError(f"Invalid LoRA weights for {name}")

    output = ROOT / "peft" / name
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temp:
        adapter = Path(temp) / name
        adapter.mkdir()
        path = adapter / "adapter_model.safetensors"
        save_file(state, str(path), metadata={"format": "pt"})
        restored = load_file(str(path))
        if restored.keys() != state.keys() or any(
            not torch.equal(restored[k], v) for k, v in state.items()
        ):
            raise ValueError("Adapter conversion failed")
        shutil.copyfile(BEST / "adapter_config.json", adapter / "adapter_config.json")
        adapter.rename(output)
    return output


if __name__ == "__main__":
    manifest = json.loads((BEST / "manifest.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["G1", "V6-RAFT", "B2", "B1"])
    model = parser.parse_args().model
    torch.set_num_threads(2)
    print(restore(model, manifest[model]))
