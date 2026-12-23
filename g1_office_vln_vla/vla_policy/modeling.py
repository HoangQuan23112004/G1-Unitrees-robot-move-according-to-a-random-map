"""Loading and batching shared by training and serving. Works with Qwen2.5-VL, Qwen3-VL and Qwen3.5 chat models."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

from g1_office_vln_vla.vla_policy.pixel_goal import SYSTEM_PROMPT_V2, mirror_text

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
HISTORY_WH, EGO_WH, MAP_WH = (224, 160), (448, 320), (320, 320)       # multiples of the 32-pixel visual token


def load_processor(name: str):
    p = AutoProcessor.from_pretrained(name)
    ip = p.image_processor
    lo, hi = 28 * 28, 512 * 512                                          # keep the sizes chosen above: no upscaling
    for key, val in (("min_pixels", lo), ("max_pixels", hi)):
        if hasattr(ip, key):
            setattr(ip, key, val)
    ip.size = {"shortest_edge": lo, "longest_edge": hi}
    p.tokenizer.padding_side = "right"
    return p


def load_model(name: str, adapter: Optional[str] = None, four_bit: bool = True, trainable: bool = False):
    kw: Dict = dict(device_map="auto") if torch.cuda.is_available() else {}
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if four_bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    try:
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:                                                    # transformers < 4.56
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=dtype, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model


def images_of(messages: Sequence[Dict], mirror: bool = False) -> List[Image.Image]:
    paths = [c["image"] for m in messages for c in m["content"] if c["type"] == "image"]
    out = []
    for i, p in enumerate(paths):
        is_map, is_ego = i == len(paths) - 1, i == len(paths) - 2
        if mirror and is_map:
            p = p.replace(".png", ".flip.png")
        im = Image.open(p).convert("RGB").resize(MAP_WH if is_map else EGO_WH if is_ego else HISTORY_WH, Image.BICUBIC)
        out.append(ImageOps.mirror(im) if mirror and not is_map else im)
    return out


def strip(messages: Sequence[Dict], mirror: bool = False) -> List[Dict]:
    """Messages for the chat template: image placeholders only, text mirrored if asked."""
    flip = lambda m, t: SYSTEM_PROMPT_V2 if m["role"] == "system" else mirror_text(t) if mirror else t
    return [{"role": m["role"], "content": [{"type": "image"} if c["type"] == "image" else {"type": "text", "text": flip(m, c["text"])} for c in m["content"]]}
            for m in messages]


def encode(processor, batch: Sequence[Tuple[Sequence[Dict], bool]], with_answer: bool, prefixes: Optional[Sequence[str]] = None):
    """Tokenise (messages, mirror) pairs. With answers, labels cover only the assistant turn including its end token."""
    tpl = processor.apply_chat_template
    images = [images_of(m, f) for m, f in batch]
    if not with_answer:
        processor.tokenizer.padding_side = "left"
        text = [tpl(strip(m, f), tokenize=False, add_generation_prompt=True) + p for (m, f), p in zip(batch, prefixes or [""] * len(batch))]
        return processor(text=text, images=images, padding=True, return_tensors="pt")
    processor.tokenizer.padding_side = "right"
    prompts = [tpl(strip(m[:-1], f), tokenize=False, add_generation_prompt=True) for m, f in batch]
    end = processor.tokenizer.eos_token
    full = [p + strip([m[-1]], f)[0]["content"][0]["text"] + end for p, (m, f) in zip(prompts, batch)]
    enc = processor(text=full, images=images, padding=True, return_tensors="pt")
    labels = torch.full_like(enc["input_ids"], -100)
    for i, (p, t) in enumerate(zip(prompts, full)):
        n_answer = len(processor.tokenizer(t[len(p):], add_special_tokens=False)["input_ids"])
        n = int(enc["attention_mask"][i].sum())
        labels[i, n - n_answer:n] = enc["input_ids"][i, n - n_answer:n]
    enc["labels"] = labels
    return enc
