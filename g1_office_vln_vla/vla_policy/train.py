"""QLoRA fine-tuning of the pixel-goal VLN policy (built for a 24 GB Colab L4).

    python -m g1_office_vln_vla.vla_policy.train --data runs/bc/*.jsonl --out runs/lora0
    python -m g1_office_vln_vla.vla_policy.train --data runs/bc/*.jsonl runs/dagger1/*.jsonl --init runs/lora0 --out runs/lora1
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import time
from pathlib import Path

import torch

from g1_office_vln_vla.vla_policy.modeling import DEFAULT_MODEL, encode, load_model, load_processor
from g1_office_vln_vla.vla_policy.pixel_goal import parse_action
from g1_office_vln_vla.vla_policy.samples import read, read_matched


def bucket(sample) -> str:
    a = parse_action(sample["messages"][-1]["content"][0]["text"])
    if a[0] == "GOAL":
        return "GOAL_" + ("L" if a[1] < 350 else "R" if a[1] > 650 else "C")
    return a[0] if a[0] == "STOP" else "TURN_" + ("L" if a[1] > 0 else "R")


def evaluate(model, proc, samples, batch=8):
    """Teacher-agreement on held-out scenes. A sanity check only: closed-loop SR/SPL is what counts."""
    model.eval()
    stats = collections.defaultdict(list)
    for i in range(0, len(samples), batch):
        part = samples[i:i + batch]
        enc = encode(proc, [(s["messages"][:-1], False) for s in part], False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=14, do_sample=False)
        for s, t in zip(part, proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            gt, pr = parse_action(s["messages"][-1]["content"][0]["text"]), parse_action(t)
            stats["valid"].append(pr is not None)
            stats["same_type"].append(pr is not None and pr[0] == gt[0])
            if pr and pr[0] == gt[0] == "GOAL":
                stats["pixel_error_of_1000"].append(math.hypot(pr[1] - gt[1], pr[2] - gt[2]))
            if gt[0] == "STOP":
                stats["stop_recall"].append(pr is not None and pr[0] == "STOP")
    return {k: round(float(sum(v)) / len(v), 3) for k, v in stats.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--match", nargs="+", help="one other data set per --data: each part is cut to the smaller of the two, for a fair comparison of data sets")
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--init", help="LoRA adapter to continue from (DAgger rounds)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop early and save (0 = no limit)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=200, help="steps between checkpoints of the adapter (Colab can disconnect)")
    ap.add_argument("--seed", type=int, default=0, help="initial LoRA weights, order of the samples, mirroring")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--free-layers", type=int, default=10, help="decoder layers kept without checkpointing (10 fits 24 GB at batch 8)")
    ap.add_argument("--no-checkpointing", action="store_true", help="faster, needs more memory")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)

    data, parts = read_matched(a.data, a.match)
    assert data, f"no samples match {a.data}"
    groups = [bucket(s) for s in data]
    count = collections.Counter(groups)
    print("samples:", len(data), dict(count))
    # square-root balancing: rare STOP / TURN samples are seen more often without drowning the common ones
    weights = torch.tensor([count[g] ** -0.5 for g in groups], dtype=torch.double)

    proc = load_processor(a.model)
    model = load_model(a.model, a.init, not a.no_4bit, trainable=True)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if a.no_checkpointing:
        for p in model.parameters():
            p.requires_grad_(p.requires_grad and bool(a.init))
    elif getattr(model, "is_loaded_in_4bit", False) and not a.init:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    elif torch.cuda.is_available():
        model.gradient_checkpointing_enable({"use_reentrant": False})
        model.enable_input_require_grads()
    if not a.init:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                                 target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    if not a.no_checkpointing and torch.cuda.is_available():               # spend the spare memory on not recomputing some layers
        free = [m for n, m in model.named_modules() if hasattr(m, "gradient_checkpointing") and re.search(r"language_model\.layers\.\d+$", n)][:a.free_layers]
        for m in free:
            m.gradient_checkpointing = False
        print("layers without checkpointing:", len(free))
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable: {sum(p.numel() for p in params) / 1e6:.1f} M")
    # LoRA computes in bf16 (fp32 casts are slow and double the memory); the optimizer updates fp32 master copies
    masters = [p.detach().float().clone().requires_grad_(True) for p in params]
    if torch.cuda.is_available():
        for p in params:
            p.data = p.data.to(torch.bfloat16)
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(masters, lr=a.lr, weight_decay=0.01) if torch.cuda.is_available() else torch.optim.AdamW(masters, lr=a.lr)
    except ImportError:
        opt = torch.optim.AdamW(masters, lr=a.lr, weight_decay=0.01)

    total = a.max_steps or max(1, int(len(data) * a.epochs / (a.batch * a.accum)))
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    order = torch.multinomial(weights, total * a.batch * a.accum, replacement=True).tolist()
    loader = torch.utils.data.DataLoader([(data[i]["messages"], random.random() < 0.5) for i in order], batch_size=a.batch,
                                         collate_fn=lambda b: encode(proc, b, True), num_workers=4 if torch.cuda.is_available() else 0)
    device, t0, run, log = next(p for p in params).device, time.time(), 0.0, []
    model.train()
    for i, enc in enumerate(loader):
        # the answer is the tail of the sequence: skip the 150k-wide logits of the ~600 prompt tokens
        keep = enc["labels"].shape[1] - int((enc["labels"] != -100).any(0).nonzero()[0]) + 1
        enc["labels"] = enc["labels"][:, -keep:]
        loss = model(**enc.to(device), logits_to_keep=keep).loss / a.accum
        loss.backward()
        run += float(loss.detach())
        if (i + 1) % a.accum:
            continue
        for p, w in zip(params, masters):
            w.grad = None if p.grad is None else p.grad.float()
            p.grad = None
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for p, w in zip(params, masters):
                p.copy_(w)
        step = (i + 1) // a.accum
        log.append(run); run = 0.0
        if step % 10 == 0 or step == total or step == 1:
            el = time.time() - t0
            print(f"step {step}/{total}  loss {sum(log[-10:]) / len(log[-10:]):.4f}  {el / 60:.1f} min, {el / step * (total - step) / 60:.1f} min left", flush=True)
        if a.save_every and step % a.save_every == 0 and step < total:
            model.save_pretrained(a.out)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print("time limit reached, saving")
            break
    out = Path(a.out)
    model.save_pretrained(out)
    info = dict(model=a.model, seed=a.seed, init=a.init, data=a.data,
                samples=len(data), parts=parts, classes=dict(count), steps=len(log), loss_first=log[0], loss_last=sum(log[-10:]) / len(log[-10:]))
    if torch.cuda.is_available():
        info["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    val = read(a.val)
    if val:
        random.shuffle(val)
        info["val"] = evaluate(model, proc, val[:160])
    (out / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
