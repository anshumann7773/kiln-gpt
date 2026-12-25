"""Multiple-choice tests, scored the same way for Kiln and for GPT-2.

For each question the model reads the context followed by every possible
ending; the ending with the lowest average loss per token is its answer (this
is "acc_norm" in the literature). No generation and no prompt tricks, so a
small model and a large one are compared fairly.

  HellaSwag  pick the sensible continuation of an everyday scene (10,042 questions)
  ARC-Easy   grade-school science questions (2,376 in the test set)
  ARC-Challenge  the harder ones (1,172)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass
class Item:
    context: str
    endings: list[str]
    label: int


def _parquet(repo: str, path: str, root: str) -> str:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, path, repo_type="dataset", local_dir=root)


def load_hellaswag(root="raw") -> list[Item]:
    import pyarrow.parquet as pq

    t = pq.read_table(_parquet("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", root)).to_pylist()
    return [Item(r["ctx"], [" " + e for e in r["endings"]], int(r["label"])) for r in t]


def load_arc(subset: str = "ARC-Easy", root="raw") -> list[Item]:
    import pyarrow.parquet as pq

    t = pq.read_table(_parquet("allenai/ai2_arc", f"{subset}/test-00000-of-00001.parquet", root)).to_pylist()
    items = []
    for r in t:
        labels = list(r["choices"]["label"])
        if r["answerKey"] not in labels:
            continue
        items.append(Item(f"Question: {r['question']}\nAnswer:", [" " + c for c in r["choices"]["text"]],
                          labels.index(r["answerKey"])))
    return items


@torch.no_grad()
def score(items: list[Item], encode: Callable[[str], list[int]], forward: Callable[[torch.Tensor], torch.Tensor],
          prefix: list[int], max_len: int, device, batch: int = 32) -> dict:
    """Accuracy on `items`. `forward` maps (B, T) token ids to (B, T, V) logits.
    `prefix` is put before every context (Kiln: <|bos|>; GPT-2: <|endoftext|>)."""
    rows, owners, spans = [], [], []
    for qi, it in enumerate(items):
        ctx = prefix + encode(it.context)
        for e in it.endings:
            end = encode(e)
            ids = (ctx + end)[-max_len:]
            rows.append(ids)
            owners.append(qi)
            spans.append(len(end))
    losses = [0.0] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))  # similar lengths together: less padding
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        T = max(len(rows[i]) for i in idx)
        x = torch.zeros(len(idx), T, dtype=torch.long)
        for j, i in enumerate(idx):
            x[j, : len(rows[i])] = torch.tensor(rows[i])
        logits = forward(x.to(device)).float()
        lp = F.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:].to(device), reduction="none")
        for j, i in enumerate(idx):
            n = len(rows[i])
            losses[i] = float(lp[j, n - 1 - spans[i] : n - 1].mean())
    best: dict[int, tuple[float, int]] = {}
    k = 0
    for qi, it in enumerate(items):
        for ei in range(len(it.endings)):
            if qi not in best or losses[k] < best[qi][0]:
                best[qi] = (losses[k], ei)
            k += 1
    correct = sum(best[qi][1] == it.label for qi, it in enumerate(items))
    chance = sum(1 / len(it.endings) for it in items) / len(items)
    return dict(accuracy=correct / len(items), n=len(items), chance=chance)
