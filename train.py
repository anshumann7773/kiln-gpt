"""Pre-training: teach the model to continue web text.

Examples
  python train.py --preset gpt2 --tokens 200e6 --out runs/gpt2        # the video's design
  python train.py --preset modern --tokens 200e6 --out runs/modern    # all upgrades
  python train.py --preset modern --no-muon ...                       # switch one thing off

Every run writes runs/<name>/log.jsonl (one line per evaluation) and
checkpoints that `--resume` continues from.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from kiln.data import TokenStream, bits_per_byte
from kiln.model import GPT, GPTConfig
from kiln.muon import Muon
from kiln.tokenizer import Tokenizer


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["gpt2", "modern"], default="modern")
    # switches; None = take the preset's value
    for name in ["rope", "rmsnorm", "qk_norm", "relu2", "tied"]:
        p.add_argument(f"--{name.replace('_', '-')}", dest=name, action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--softcap", type=float, default=None)
    p.add_argument("--muon", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--schedule", choices=["cosine", "warmdown"], default=None)
    # size
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-embd", type=int, default=512)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    # budget
    p.add_argument("--tokens", type=float, default=200e6, help="training tokens")
    p.add_argument("--batch-tokens", type=int, default=2**17, help="tokens per optimizer step")
    p.add_argument("--micro-batch", type=int, default=16, help="sequences per forward pass")
    # learning rates
    p.add_argument("--lr", type=float, default=None, help="AdamW lr (gpt2 preset: all weights)")
    p.add_argument("--embed-lr", type=float, default=0.2, help="modern: AdamW lr of the input table")
    p.add_argument("--head-lr", type=float, default=0.004, help="modern: AdamW lr of the output layer")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--warmdown", type=float, default=0.4, help="fraction of steps at the end where lr falls to 0")
    p.add_argument("--weight-decay", type=float, default=0.1)
    # data and output
    p.add_argument("--data", default="data")
    p.add_argument("--tokenizer", default="tokenizer.json")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-tokens", type=float, default=4e6)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    modern = a.preset == "modern"
    defaults = dict(rope=modern, rmsnorm=modern, qk_norm=modern, relu2=modern, tied=not modern,
                    softcap=15.0 if modern else 0.0, muon=modern, schedule="warmdown" if modern else "cosine")
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.lr is None:
        a.lr = 6e-4 if not a.muon else 0.004  # 6e-4 = GPT-2 small, as in the video's follow-up
    return a


def lr_factor(step: int, total: int, a) -> float:
    if a.schedule == "cosine":  # GPT-2 recipe: short warm-up, cosine down to 10%
        warm = max(1, int(0.02 * total))
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
    # warmdown: flat, then a straight line to zero at the end
    start = int((1 - a.warmdown) * total)
    return 1.0 if step < start else max(0.0, (total - step) / max(1, total - start))


def build_optimizers(model: GPT, a):
    scale = (a.n_embd / 768) ** -0.5  # AdamW lrs for the tables shrink with width (nanochat, tuned at 768)
    if not a.muon:
        tables = [] if a.tied else [model.wte.weight, model.lm_head.weight]
        ids = {id(p) for p in tables}
        decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and id(p) not in ids]
        no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
        groups = [dict(params=decay, weight_decay=a.weight_decay, lr=a.lr), dict(params=no_decay, weight_decay=0.0, lr=a.lr)]
        if tables:  # an untied table starts at scale 1 (input) or near 0 (output) and needs its own lr
            groups += [dict(params=[model.wte.weight], weight_decay=0.0, lr=a.embed_lr * scale),
                       dict(params=[model.lm_head.weight], weight_decay=0.0, lr=a.head_lr * scale)]
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=a.device == "cuda")
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
        return [opt]
    matrices = [p for n, p in model.blocks.named_parameters() if p.dim() == 2]
    other_block = [p for n, p in model.blocks.named_parameters() if p.dim() != 2]  # LayerNorm weights if any
    groups = [dict(params=[model.wte.weight], lr=a.embed_lr if not a.tied else a.lr)]
    if model.wpe is not None:
        groups.append(dict(params=[model.wpe.weight], lr=a.lr))
    if not a.tied:
        groups.append(dict(params=[model.lm_head.weight], lr=a.head_lr))
    norm_f = list(model.norm_f.parameters())
    if other_block or norm_f:
        groups.append(dict(params=other_block + norm_f, lr=a.lr))
    for g in groups:
        g["lr"] *= scale if not a.tied else 1.0
        g["base_lr"] = g["lr"]
    adam = torch.optim.AdamW(groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, fused=a.device == "cuda")
    muon = Muon(matrices, lr=a.muon_lr)
    for g in muon.param_groups:
        g["base_lr"] = a.muon_lr
    return [adam, muon]


def main(argv=None):
    a = get_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    tok = Tokenizer.load(a.tokenizer)
    cfg = GPTConfig(vocab_size=tok.vocab_size, seq_len=a.seq_len, n_layer=a.n_layer, n_head=a.n_head,
                    n_embd=a.n_embd, rope=a.rope, rmsnorm=a.rmsnorm, qk_norm=a.qk_norm, relu2=a.relu2,
                    tied=a.tied, softcap=a.softcap)
    model = GPT(cfg).to(device)
    print(f"parameters: {model.num_params() / 1e6:.1f}M ({model.num_params(False) / 1e6:.1f}M without token tables)")

    data = Path(a.data)
    train = TokenStream(sorted(data.glob("train_*.bin")), a.seq_len, seed=a.seed)
    val_file = data / "val.bin"
    tokens_per_micro = a.micro_batch * a.seq_len
    accum = max(1, a.batch_tokens // tokens_per_micro)
    batch_tokens = accum * tokens_per_micro
    total_steps = int(a.tokens // batch_tokens)
    print(f"{total_steps} steps x {batch_tokens} tokens, {accum} micro-batches each; train data {train.total / 1e6:.0f}M tokens")

    opts = build_optimizers(model, a)
    use_fp16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] < 8
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    autocast = torch.autocast(device.type, dtype=amp_dtype) if device.type == "cuda" else nullcontext()
    scaler = torch.amp.GradScaler(enabled=use_fp16)
    step = 0
    elapsed = 0.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        scaler.load_state_dict(ck["scaler"])
        step, elapsed = ck["step"], ck["elapsed"]
        train.rng = __import__("numpy").random.default_rng(a.seed + step)
        print(f"resumed at step {step}")
    fwd = torch.compile(model) if a.compile and device.type == "cuda" else model

    (out / "config.json").write_text(json.dumps({"args": vars(a), "model": cfg.to_dict(),
                                                 "params": model.num_params(), "flops_per_token": model.flops_per_token()}, indent=1))
    log = open(out / "log.jsonl", "a")
    fpt = model.flops_per_token()

    def evaluate():
        bpb = bits_per_byte(model, val_file, tok, a.seq_len, a.micro_batch, int(a.eval_tokens), device, autocast)
        rec = dict(step=step, tokens=step * batch_tokens, bpb=bpb, time=elapsed)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        return bpb

    def save(name):
        torch.save(dict(model=model.state_dict(), config=cfg.to_dict(), opts=[o.state_dict() for o in opts],
                        scaler=scaler.state_dict(), step=step, elapsed=elapsed, args=vars(a)), out / name)

    t_last = time.time()
    while step < total_steps:
        if step % a.eval_every == 0:
            print(f"step {step:5d} | val {evaluate():.4f} bits/byte")
        f = lr_factor(step, total_steps, a)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * f
        if a.muon:  # momentum warm-up for Muon, as in modded-nanogpt
            m = min(step / 300, 1) * 0.1 + 0.85
            for g in opts[1].param_groups:
                g["momentum"] = m
        t0 = time.time()
        loss_sum = 0.0
        for _ in range(accum):
            x, y = train.batch(a.micro_batch, device)
            with autocast:
                loss = fwd(x, y) / accum
            scaler.scale(loss).backward()
            loss_sum += float(loss.detach())
        for o in opts:
            scaler.unscale_(o)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            scaler.step(o)
        scaler.update()
        for o in opts:
            o.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        step += 1
        if step > 3:  # leave out compilation
            elapsed += dt
        if step % 10 == 0:
            tflops = fpt * batch_tokens / dt / 1e12
            print(f"step {step:5d} | loss {loss_sum:.4f} | grad norm {float(norm):.2f} | lr x{f:.2f} | "
                  f"{batch_tokens / dt / 1e3:.0f}k tok/s | {tflops:.1f} TFLOP/s | {elapsed / 60:.1f} min")
        if step % a.save_every == 0 or time.time() - t_last > 900:
            save("last.pt")
            t_last = time.time()
    bpb = evaluate()
    print(f"final val {bpb:.4f} bits/byte after {elapsed / 60:.1f} min")
    save("last.pt")
    torch.save(dict(model=model.state_dict(), config=cfg.to_dict()), out / "model.pt")


if __name__ == "__main__":
    main()
