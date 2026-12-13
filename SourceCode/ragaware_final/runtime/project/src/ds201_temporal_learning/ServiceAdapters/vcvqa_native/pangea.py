"""CulturalPangea backend using the revisions pinned in the reference notebook."""

import subprocess
import sys
from pathlib import Path


MODEL = "neulab/CulturalPangea-7B"
MODEL_REV = "5df045f3d042a66ee07b340ea1ce8b50e96fa58f"
VISION = "openai/clip-vit-large-patch14-336"
VISION_REV = "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
LLAVA = "https://github.com/LLaVA-VL/LLaVA-NeXT.git"
LLAVA_REV = "bce12e479bc4dfee2b9c50c88137b01ff51bd483"
TEMPLATE = "qwen_1_5"
QFORMER = "llava/model/multimodal_resampler/qformer.py"
LORA_TARGETS = r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


def revision_signature():
    return dict(id=MODEL, revision=MODEL_REV, vision=VISION, vision_revision=VISION_REV,
                llava_revision=LLAVA_REV, template=TEMPLATE)


def pangea_user_prompt(question, evidence):
    from run_vqa import question_text

    return "<image>\n" + question_text(question, evidence).replace("<image>", "[ảnh]")


def setup_source(path):
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(path)], check=True)
    current = subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                             capture_output=True, text=True)
    if current.returncode != 0 or current.stdout.strip() != LLAVA_REV:
        subprocess.run(["git", "-C", str(path), "fetch", "--depth=1", LLAVA, LLAVA_REV], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", LLAVA_REV], check=True)
    pristine, compatible = qformer_sources(path)
    source = path / QFORMER
    current = source.read_text(encoding="utf8")
    if current == pristine:
        source.write_text(compatible, encoding="utf8", newline="\n")
    elif current != compatible:
        raise ValueError("Unexpected Q-Former source changes")


def qformer_sources(path):
    pristine = subprocess.check_output(["git", "-C", str(path), "show", f"{LLAVA_REV}:{QFORMER}"],
                                       encoding="utf8")
    old = "from transformers.modeling_utils import (\n    PreTrainedModel,\n"
    new = "from transformers.modeling_utils import PreTrainedModel\nfrom transformers.pytorch_utils import (\n"
    if pristine.count(old) != 1:
        raise ValueError("Unexpected Q-Former imports in pinned revision")
    return pristine, pristine.replace(old, new, 1)


def load_backend(path, dtype):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(path), "diff", "HEAD", "--name-only"], text=True).splitlines()
    if head != LLAVA_REV or changed != [QFORMER] or (path / QFORMER).read_text(encoding="utf8") != qformer_sources(path)[1]:
        raise ValueError("LLaVA-NeXT source must match the pinned revision and its Q-Former import fix")
    sys.path.insert(0, str(path.resolve()))
    from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM

    base = snapshot_download(MODEL, revision=MODEL_REV, ignore_patterns=["trainer_state.json"])
    config = LlavaQwenConfig.from_pretrained(base)
    config.mm_vision_tower = snapshot_download(VISION, revision=VISION_REV,
        allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"])
    model = LlavaQwenForCausalLM.from_pretrained(base, config=config, torch_dtype=getattr(torch, dtype),
                                               device_map={"": 0}, attn_implementation="sdpa")
    vision = model.get_vision_tower()
    if not vision.is_loaded:
        vision.load_model(device_map={"": 0})
    vision.to(device="cuda:0", dtype=getattr(torch, dtype)).requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(base)
    return model, PangeaProcessor(tokenizer, vision.image_processor, config, getattr(torch, dtype))


class PangeaProcessor:
    def __init__(self, tokenizer, image_processor, config, dtype):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.config = config
        self.dtype = dtype

    def inputs(self, question, image, evidence="", answer=None):
        import torch
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        conv = conv_templates[TEMPLATE].copy()
        conv.append_message(conv.roles[0], pangea_user_prompt(question, evidence))
        conv.append_message(conv.roles[1], None)
        prompt = tokenizer_image_token(conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        if (prompt == IMAGE_TOKEN_INDEX).sum().item() != 1:
            raise ValueError("Expected one image placeholder in CulturalPangea input")
        pixels = process_images([image], self.image_processor, self.config)
        if isinstance(pixels, list):
            pixels = [tensor.to(dtype=self.dtype) for tensor in pixels]
        else:
            pixels = pixels.to(dtype=self.dtype)
        inputs = dict(input_ids=prompt.unsqueeze(0), images=pixels, image_sizes=[image.size])
        if answer is not None:
            response = self.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False, return_tensors="pt")
            inputs["input_ids"] = torch.cat([prompt.unsqueeze(0), response], dim=1)
            inputs["labels"] = torch.cat([torch.full_like(prompt.unsqueeze(0), -100), response], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        return inputs

    def collate(self, root, rows):
        from run_vqa import open_image

        if len(rows) != 1:
            raise ValueError("CulturalPangea collator expects batch size 1")
        row = rows[0]
        return self.inputs(row["question"], open_image(root, row), answer=row["answer"])

    def generate(self, model, question, image, evidence, max_tokens):
        inputs = self.inputs(question, image, evidence)
        device = model.get_input_embeddings().weight.device
        pixels = inputs.pop("images")
        pixels = [tensor.to(device) for tensor in pixels] if isinstance(pixels, list) else pixels.to(device)
        # This LLaVA revision generates from inputs_embeds and returns continuation tokens directly.
        tokens = model.generate(inputs["input_ids"].to(device), images=pixels, image_sizes=inputs["image_sizes"],
                                attention_mask=inputs["attention_mask"].to(device), do_sample=False,
                                max_new_tokens=max_tokens, use_cache=True)[0]
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip(), int(tokens.numel())


if __name__ == "__main__":
    setup_source(Path(sys.argv[1]))
