"""The GPT, written out in full.

One class covers two designs, so that every change can be measured on its own:

  * the GPT-2 design that Karpathy's "Let's build GPT" video builds
    (learned position table, LayerNorm, GELU, shared input/output table), and
  * a modern design with the changes that newer models use
    (rotary positions, RMSNorm, normalised queries and keys, squared ReLU,
    separate output table, softly capped logits).

Each change is a switch in GPTConfig. `docs/02-what-each-change-buys.md` has the
measured effect of each one.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16384
    seq_len: int = 1024
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    # the switches (defaults = modern design)
    rope: bool = True  # rotary position embedding instead of a learned table
    rmsnorm: bool = True  # RMSNorm without weights instead of LayerNorm
    qk_norm: bool = True  # normalise queries and keys before attention
    relu2: bool = True  # squared ReLU instead of GELU in the MLP
    tied: bool = False  # share the token table between input and output
    softcap: float = 15.0  # cap logits smoothly at +-softcap (0 = off)

    @classmethod
    def gpt2(cls, **kw) -> "GPTConfig":
        base = dict(rope=False, rmsnorm=False, qk_norm=False, relu2=False, tied=True, softcap=0.0)
        base.update(kw)
        return cls(**base)

    def to_dict(self) -> dict:
        return asdict(self)


class Norm(nn.Module):
    def __init__(self, dim: int, rms: bool):
        super().__init__()
        self.rms = rms
        self.ln = None if rms else nn.LayerNorm(dim)

    def forward(self, x):
        if self.rms:
            return F.rms_norm(x, (x.size(-1),))
        return self.ln(x)


def rope_tables(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    """cos/sin for rotary embedding, shape (seq_len, head_dim/2)."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs (first half, second half) of each head by a position-dependent angle.
    x: (B, H, T, D); cos/sin: (T, D/2)."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.cat([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos=None, sin=None, cache=None, pos: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.cfg.rope:
            q = apply_rope(q, cos[pos : pos + T], sin[pos : pos + T])
            k = apply_rope(k, cos[pos : pos + T], sin[pos : pos + T])
        if self.cfg.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        if cache is not None:
            # cache = [k_buf, v_buf] of shape (B, H, seq_len, D); fill in place
            cache[0][:, :, pos : pos + T] = k
            cache[1][:, :, pos : pos + T] = v
            k = cache[0][:, :, : pos + T]
            v = cache[1][:, :, : pos + T]
        if cache is not None and T == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif cache is not None and pos > 0:
            # several new tokens after a cached prefix: each sees the prefix and earlier new tokens
            L = pos + T
            mask = torch.ones(T, L, dtype=torch.bool, device=x.device).tril(diagonal=pos)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.relu2 = cfg.relu2
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        h = self.fc(x)
        h = F.relu(h).square() if self.relu2 else F.gelu(h, approximate="tanh")
        return self.proj(h)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n1 = Norm(cfg.n_embd, cfg.rmsnorm)
        self.attn = Attention(cfg)
        self.n2 = Norm(cfg.n_embd, cfg.rmsnorm)
        self.mlp = MLP(cfg)

    def forward(self, x, cos=None, sin=None, cache=None, pos=0):
        x = x + self.attn(self.n1(x), cos, sin, cache, pos)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = None if cfg.rope else nn.Embedding(cfg.seq_len, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = Norm(cfg.n_embd, cfg.rmsnorm)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tied:
            self.lm_head.weight = self.wte.weight
        if cfg.rope:
            cos, sin = rope_tables(cfg.seq_len, cfg.n_embd // cfg.n_head)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            self.cos = self.sin = None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        cfg = self.cfg
        std = 0.02
        nn.init.normal_(self.wte.weight, std=std if cfg.tied else 1.0)
        if self.wpe is not None:
            nn.init.normal_(self.wpe.weight, std=std)
        for b in self.blocks:
            for lin in (b.attn.qkv, b.mlp.fc):
                nn.init.normal_(lin.weight, std=std)
            for lin in (b.attn.proj, b.mlp.proj):
                if cfg.tied:  # GPT-2: scaled down by depth
                    nn.init.normal_(lin.weight, std=std / math.sqrt(2 * cfg.n_layer))
                else:  # modern: start every block as "do nothing"
                    nn.init.zeros_(lin.weight)
        if not cfg.tied:
            nn.init.normal_(self.lm_head.weight, std=0.001)

    def num_params(self, embeddings: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if not embeddings:
            n -= self.wte.weight.numel()
            if self.wpe is not None:
                n -= self.wpe.weight.numel()
        return n

    def flops_per_token(self) -> float:
        """Training FLOPs per token: 6 per weight, plus attention."""
        cfg = self.cfg
        n = self.num_params(embeddings=False)
        if cfg.tied:
            n += self.wte.weight.numel()  # the shared table is used as output layer
        attn = 12 * cfg.n_layer * cfg.n_embd * cfg.seq_len // 2  # causal: half the scores
        return 6 * n + attn

    def logits(self, idx, cache=None, pos: int = 0):
        B, T = idx.shape
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(pos, pos + T, device=idx.device))
        if self.cfg.rmsnorm:
            x = F.rms_norm(x, (x.size(-1),))  # embeddings start at scale 1, normalise once
        for i, b in enumerate(self.blocks):
            x = b(x, self.cos, self.sin, None if cache is None else cache[i], pos)
        x = self.norm_f(x)
        logits = self.lm_head(x).float()
        if self.cfg.softcap:
            c = self.cfg.softcap
            logits = c * torch.tanh(logits / c)
        return logits

    def forward(self, idx, targets=None, loss_mask=None, reduction: str = "mean"):
        logits = self.logits(idx)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction="none", ignore_index=-1)
        if reduction == "none":
            return loss.view(targets.shape)
        if loss_mask is not None:
            m = loss_mask.reshape(-1).float()
            return (loss * m).sum() / m.sum().clamp(min=1)
        valid = (targets.reshape(-1) != -1).float()
        return (loss * valid).sum() / valid.sum().clamp(min=1)

    # ---- generation with a key/value cache --------------------------------
    def new_cache(self, batch: int = 1, device=None, dtype=None):
        cfg = self.cfg
        hd = cfg.n_embd // cfg.n_head
        dtype = dtype or next(self.parameters()).dtype
        device = device or next(self.parameters()).device
        return [
            [torch.zeros(batch, cfg.n_head, cfg.seq_len, hd, device=device, dtype=dtype) for _ in range(2)]
            for _ in range(cfg.n_layer)
        ]

    @torch.no_grad()
    def generate(self, prompt: list[int], max_new: int, temperature: float = 0.8, top_k: int = 50,
                 stop: set[int] | None = None, seed: int | None = None):
        """Yields (token, probability, top-5 list) one token at a time."""
        device = next(self.parameters()).device
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        prompt = prompt[-(self.cfg.seq_len - max_new):] if len(prompt) + max_new > self.cfg.seq_len else prompt
        cache = self.new_cache(1, device)
        logits = self.logits(torch.tensor([prompt], device=device), cache, 0)[0, -1]
        pos = len(prompt)
        for _ in range(max_new):
            probs = F.softmax(logits, dim=-1)
            top = torch.topk(probs, 5)
            if temperature <= 0:
                tok = int(top.indices[0])
            else:
                l = logits / temperature
                if top_k:
                    kth = torch.topk(l, top_k).values[-1]
                    l = torch.where(l < kth, torch.full_like(l, -float("inf")), l)
                tok = int(torch.multinomial(F.softmax(l, dim=-1), 1, generator=g))
            yield tok, float(probs[tok]), list(zip(top.indices.tolist(), top.values.tolist()))
            if stop and tok in stop or pos >= self.cfg.seq_len:
                return
            logits = self.logits(torch.tensor([[tok]], device=device), cache, pos)[0, -1]
            pos += 1
