"""Chat tuning: turn the text continuer into an assistant.

The pre-trained model only continues text. Here it reads conversations in the
chat format (<|user_start|> ... <|assistant_start|> ...) and learns only from
the assistant's words (the user's turns are masked out of the loss).

Data: smol-smoltalk (HuggingFace, Apache 2.0), conversations written for
small models, plus kiln/identity.py so the model knows what it is.

  python sft.py --base runs/main/model.pt --out runs/chat
"""

import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from kiln.identity import conversations as identity_conversations
from kiln.model import GPT, GPTConfig
from kiln.muon import Muon
from kiln.tokenizer import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--out", required=True)
p.add_argument("--tokenizer", default="tokenizer.json")
p.add_argument("--conversations", type=int, default=200_000, help="how many smol-smoltalk conversations")
p.add_argument("--identity", type=int, default=600)
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--micro-batch", type=int, default=16)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--lr-scale", type=float, default=0.1, help="fraction of the pre-training learning rates")
p.add_argument("--raw", default="raw")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
device = torch.device(a.device)
torch.manual_seed(a.seed)
tok = Tokenizer.load(a.tokenizer)
ck = torch.load(a.base, map_location=device)
cfg = GPTConfig(**ck["config"])
model = GPT(cfg).to(device)
model.load_state_dict(ck["model"])
T = cfg.seq_len


def load_smoltalk(n):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    convs = []
    for i in range(4):
        f = hf_hub_download("HuggingFaceTB/smol-smoltalk", f"data/train-0000{i}-of-00004.parquet",
                            repo_type="dataset", local_dir=a.raw)
        convs += pq.read_table(f, columns=["messages"]).column(0).to_pylist()
        if len(convs) >= n:
            break
    out = []
    for msgs in convs[:n]:
        system = ""
        clean = []
        for m in msgs:
            if m["role"] == "system":
                system = m["content"].strip() + "\n\n"
            elif m["role"] in ("user", "assistant"):
                c = m["content"]
                if m["role"] == "user" and system and not clean:
                    c, system = system + c, ""
                clean.append({"role": m["role"], "content": c})
        if clean and clean[0]["role"] == "user" and clean[-1]["role"] == "assistant":
            out.append(clean)
    return out


params_m = f"{model.num_params() / 1e6:.0f}"
convs = load_smoltalk(a.conversations) + identity_conversations(a.identity, params=params_m, seed=a.seed)
random.Random(a.seed).shuffle(convs)
print(f"{len(convs)} conversations")

# pack conversations into rows of T+1 tokens; padding has mask 0
rows, masks = [], []
cur, cm = [], []
dropped = 0
for c in convs:
    ids, m = tok.encode_chat(c)
    if len(ids) > T + 1:
        ids, m = ids[: T + 1], m[: T + 1]
        dropped += 1
    if len(cur) + len(ids) > T + 1:
        pad = T + 1 - len(cur)
        rows.append(cur + [tok.bos] * pad)
        masks.append(cm + [0] * pad)
        cur, cm = [], []
    cur += ids
    cm += m
rows = torch.tensor(rows)
masks = torch.tensor(masks)
print(f"{len(rows)} rows of {T} tokens, {int(masks.sum()) / 1e6:.1f}M tokens learned from; {dropped} long conversations cut")

# hold out 2% of rows to watch over-fitting
n_val = max(1, len(rows) // 50)
val_x, val_m = rows[:n_val], masks[:n_val]
tr_x, tr_m = rows[n_val:], masks[n_val:]

pre = ck.get("args") or {}
scale = (cfg.n_embd / 768) ** -0.5
matrices = [p for p in model.blocks.parameters() if p.dim() == 2]
rest = [p for n, p in model.named_parameters() if not n.startswith("blocks.") or p.dim() != 2]
adam = torch.optim.AdamW([dict(params=[model.wte.weight], lr=0.2 * scale * a.lr_scale),
                          dict(params=[p for p in rest if p is not model.wte.weight], lr=0.004 * scale * a.lr_scale)],
                         betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0)
muon = Muon(matrices, lr=0.02 * a.lr_scale)
opts = [adam, muon]
for o in opts:
    for g in o.param_groups:
        g["base_lr"] = g["lr"]

use_fp16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] < 8
autocast = torch.autocast(device.type, dtype=torch.float16 if use_fp16 else torch.bfloat16) if device.type == "cuda" else nullcontext()
scaler = torch.amp.GradScaler(enabled=use_fp16)
steps = int(a.epochs * len(tr_x) / (a.micro_batch * a.accum))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
log = open(out / "log.jsonl", "w")


@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0.0
    for i in range(0, len(val_x), a.micro_batch):
        x = val_x[i : i + a.micro_batch].to(device)
        m = val_m[i : i + a.micro_batch].to(device)
        with autocast:
            l = model(x[:, :-1], x[:, 1:], reduction="none")
        tot += float((l.float() * m[:, 1:]).sum())
        n += float(m[:, 1:].sum())
    model.train()
    return tot / n


rng = np.random.default_rng(a.seed)
order = rng.permutation(len(tr_x))
pos = 0
t0 = time.time()
for step in range(steps + 1):
    if step % 100 == 0 or step == steps:
        v = val_loss()
        log.write(json.dumps(dict(step=step, val_loss=v, time=time.time() - t0)) + "\n")
        log.flush()
        print(f"step {step}/{steps} | val loss {v:.4f} | {(time.time() - t0) / 60:.1f} min")
    if step == steps:
        break
    f = 1 - step / steps
    for o in opts:
        for g in o.param_groups:
            g["lr"] = g["base_lr"] * f
    for _ in range(a.accum):
        if pos + a.micro_batch > len(order):
            order, pos = rng.permutation(len(tr_x)), 0
        idx = order[pos : pos + a.micro_batch]
        pos += a.micro_batch
        x = tr_x[idx].to(device)
        m = tr_m[idx].to(device)
        with autocast:
            loss = model(x[:, :-1], x[:, 1:], loss_mask=m[:, 1:]) / a.accum
        scaler.scale(loss).backward()
    for o in opts:
        scaler.unscale_(o)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for o in opts:
        scaler.step(o)
    scaler.update()
    for o in opts:
        o.zero_grad(set_to_none=True)

torch.save(dict(model=model.state_dict(), config=cfg.to_dict()), out / "model.pt")
print("saved", out / "model.pt")
