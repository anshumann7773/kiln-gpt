"""Pack a model into one file for the browser: 8-bit weights + tokenizer.

Each weight matrix is stored as int8 with one float32 scale per row
(w ~= scale[row] * q[row, col]), which makes the file 4x smaller than
float32. `--check` measures how much this costs in bits per byte.

  python export.py --model runs/chat/model.pt --out web/kiln.bin --check

File layout: b"KILN", uint32 header length, JSON header, then tensors, each
starting at a multiple of 16 bytes (offsets in the header).
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from kiln.model import GPT, GPTConfig
from kiln.tokenizer import SPLIT_PATTERN, Tokenizer


def quantize(w: torch.Tensor):
    w = w.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_model(model: GPT) -> GPT:
    """Replace every matrix by its 8-bit version (to measure the loss in quality)."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 2:
                q, s = quantize(p)
                p.copy_(q.float() * s[:, None])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="compare bits per byte before and after 8-bit")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()

    tok = Tokenizer.load(a.tokenizer)
    ck = torch.load(a.model, map_location="cpu")
    cfg = GPTConfig(**ck["config"])
    assert cfg.rope and cfg.rmsnorm and cfg.qk_norm and cfg.relu2 and not cfg.tied, "the browser engine runs the modern design"
    sd = ck["model"]

    names = ["wte.weight"]
    for i in range(cfg.n_layer):
        names += [f"blocks.{i}.attn.qkv.weight", f"blocks.{i}.attn.proj.weight",
                  f"blocks.{i}.mlp.fc.weight", f"blocks.{i}.mlp.proj.weight"]
    names.append("lm_head.weight")
    assert set(names) == set(sd), set(sd) ^ set(names)

    blobs, tensors, off = [], {}, 0

    def add(name, arr: np.ndarray):
        nonlocal off
        pad = (-off) % 16
        if pad:
            blobs.append(b"\0" * pad)
            off += pad
        b = arr.tobytes()
        tensors[name] = dict(offset=off, dtype=str(arr.dtype), shape=list(arr.shape))
        blobs.append(b)
        off += len(b)

    for n in names:
        q, s = quantize(sd[n])
        add(n + ".q", q.numpy())
        add(n + ".scale", s.numpy().astype(np.float32))

    header = dict(
        format=1, config=cfg.to_dict(), tensors=tensors,
        tokenizer=dict(pattern=SPLIT_PATTERN, merges=tok.merges, special=tok.special),
        params=sum(v.numel() for v in sd.values()),
    )
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-(8 + len(hb))) % 16)  # so that tensor offsets are 16-aligned in the file too
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(b"KILN" + struct.pack("<I", len(hb)) + hb)
        for b in blobs:
            f.write(b)
    print(f"wrote {a.out}: {(8 + len(hb) + off) / 1e6:.1f} MB")

    if a.check:
        from contextlib import nullcontext

        from kiln.data import bits_per_byte

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ac = torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else nullcontext()
        m = GPT(cfg).to(dev)
        m.load_state_dict(sd)
        full = bits_per_byte(m, Path(a.data) / "val.bin", tok, cfg.seq_len, 8, int(2e6), dev, ac)
        q = bits_per_byte(dequantize_model(m), Path(a.data) / "val.bin", tok, cfg.seq_len, 8, int(2e6), dev, ac)
        print(f"bits/byte: {full:.4f} full precision, {q:.4f} with 8-bit weights ({100 * (q / full - 1):+.2f}%)")
        Path("results").mkdir(exist_ok=True)
        Path("results/int8_check.json").write_text(json.dumps(dict(full_precision_bpb=full, int8_bpb=q), indent=1))


if __name__ == "__main__":
    main()
