"""Score a model on HellaSwag, ARC-Easy and ARC-Challenge (and bits per byte).

  python evaluate.py --model runs/main/model.pt --out results/kiln_base.json
  python evaluate.py --hf gpt2 --out results/gpt2.json        # OpenAI's GPT-2 small, same code
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from kiln.evals import load_arc, load_hellaswag, score

p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--model")
g.add_argument("--hf", help="a HuggingFace model name, e.g. gpt2")
p.add_argument("--tokenizer", default="tokenizer.json")
p.add_argument("--tasks", default="hellaswag,arc_easy,arc_challenge")
p.add_argument("--limit", type=int, default=None, help="first N questions per task (quick checks)")
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
device = torch.device(a.device)
half = torch.float16 if device.type == "cuda" and torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16
autocast = torch.autocast(device.type, dtype=half) if device.type == "cuda" else nullcontext()

if a.model:
    from kiln.model import GPT, GPTConfig
    from kiln.tokenizer import Tokenizer

    tok = Tokenizer.load(a.tokenizer)
    ck = torch.load(a.model, map_location=device)
    model = GPT(GPTConfig(**ck["config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    encode, prefix, max_len = tok.encode, [tok.bos], model.cfg.seq_len
    params = model.num_params()

    def forward(x):
        with autocast:
            return model.logits(x)
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    htok = AutoTokenizer.from_pretrained(a.hf)
    model = AutoModelForCausalLM.from_pretrained(a.hf).to(device).eval()
    encode = lambda s: htok.encode(s, add_special_tokens=False)
    prefix, max_len = [htok.bos_token_id or htok.eos_token_id], model.config.max_position_embeddings
    params = sum(p.numel() for p in model.parameters())

    def forward(x):
        with autocast:
            return model(x).logits

tasks = {"hellaswag": load_hellaswag, "arc_easy": lambda: load_arc("ARC-Easy"),
         "arc_challenge": lambda: load_arc("ARC-Challenge")}
res = {"model": a.model or a.hf, "params": params}
for name in a.tasks.split(","):
    items = tasks[name]()[: a.limit]
    t0 = time.time()
    r = score(items, encode, forward, prefix, max_len, device)
    res[name] = r
    print(f"{name:14s} {100 * r['accuracy']:.2f}%  (chance {100 * r['chance']:.1f}%, {r['n']} questions, {time.time() - t0:.0f}s)")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
