"""Training text: FineWeb-Edu, turned into token files.

FineWeb-Edu (HuggingFace, ODC-By licence) is web pages that a classifier rated
as educational. Every document starts with <|bos|>, and all documents are glued
into one long stream of 16-bit token ids saved as .bin files.

Validation uses documents from a shard that training never reads.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

REPO = "HuggingFaceFW/fineweb-edu"
TRAIN_SHARDS = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(13)]  # ~0.85B of our tokens each
VAL_SHARD = "sample/10BT/013_00000.parquet"


def download(name: str, root: str | Path) -> Path:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=str(root)))


def iter_texts(parquet: Path, start: int = 0, stop: int | None = None, batch: int = 1024):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet)
    i = 0
    for b in pf.iter_batches(batch_size=batch, columns=["text"]):
        for t in b.column(0).to_pylist():
            if i >= start and (stop is None or i < stop):
                yield t
            i += 1
            if stop is not None and i >= stop:
                return


def tokenize_to_bin(tok, texts, out: Path, max_tokens: int | None = None, threads: int = 8, chunk: int = 4096) -> int:
    """Write <|bos|> doc <|bos|> doc ... as uint16 to `out`. Returns token count."""
    assert tok.vocab_size < 2**16
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    buf: list[str] = []
    with open(out, "wb") as f:

        def flush():
            nonlocal n
            for ids in tok.encode_batch(buf, threads=threads):
                arr = np.array([tok.bos, *ids], dtype=np.uint16)
                if max_tokens is not None and n + len(arr) > max_tokens:
                    arr = arr[: max_tokens - n]
                f.write(arr.tobytes())
                n += len(arr)
                if max_tokens is not None and n >= max_tokens:
                    return True
            buf.clear()
            return False

        for t in texts:
            buf.append(t)
            if len(buf) >= chunk and flush():
                return n
        if buf:
            flush()
    return n


class TokenStream:
    """Random windows from one or more .bin files (memory-mapped)."""

    def __init__(self, files: list[Path], seq_len: int, seed: int = 0):
        self.arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.sizes = np.array([len(a) for a in self.arrays], dtype=np.float64)
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    @property
    def total(self) -> int:
        return int(self.sizes.sum())

    def batch(self, B: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        T = self.seq_len
        which = self.rng.choice(len(self.arrays), size=B, p=self.sizes / self.sizes.sum())
        rows = []
        for w in which:
            a = self.arrays[w]
            s = int(self.rng.integers(0, len(a) - T - 1))
            rows.append(np.asarray(a[s : s + T + 1], dtype=np.int64))
        x = torch.from_numpy(np.stack(rows))
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
        return x[:, :-1], x[:, 1:]


def val_batches(file: Path, seq_len: int, B: int, n_tokens: int, device):
    """The same fixed windows every time, so numbers are comparable between runs."""
    a = np.memmap(file, dtype=np.uint16, mode="r")
    step = seq_len + 1
    n = min(n_tokens, len(a)) // step
    for i in range(0, n, B):
        rows = [np.asarray(a[j * step : (j + 1) * step], dtype=np.int64) for j in range(i, min(i + B, n))]
        x = torch.from_numpy(np.stack(rows)).to(device)
        yield x[:, :-1], x[:, 1:]


def token_byte_lengths(tok, device) -> torch.Tensor:
    """UTF-8 length of each token; special tokens count as 0 bytes."""
    lens = [0 if i in tok.special_by_id else len(tok.vocab[i]) for i in range(tok.vocab_size)]
    return torch.tensor(lens, dtype=torch.float32, device=device)


@torch.no_grad()
def bits_per_byte(model, file: Path, tok, seq_len: int, B: int, n_tokens: int, device, autocast) -> float:
    """Validation loss that does not depend on the tokenizer: total information
    (in bits) the model needs per byte of text. Lower is better."""
    lens = token_byte_lengths(tok, device)
    nats = 0.0
    nbytes = 0.0
    model.eval()
    for x, y in val_batches(file, seq_len, B, n_tokens, device):
        with autocast:
            loss = model(x, y, reduction="none")
        b = lens[y]
        nats += float((loss.float() * (b > 0)).sum())
        nbytes += float(b.sum())
    model.train()
    return nats / (np.log(2) * nbytes)
