"""Download FineWeb-Edu and turn it into token files for train.py.

  python prepare.py --shards 2          # about 1.7 billion training tokens
  python prepare.py --train-tokenizer   # (re)learn tokenizer.json first; takes ~3 min

Writes data/train_00.bin, data/train_01.bin, ... and data/val.bin.
"""

import argparse
import time
from pathlib import Path

from kiln.data import TRAIN_SHARDS, VAL_SHARD, download, iter_texts, tokenize_to_bin
from kiln.tokenizer import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--shards", type=int, default=2)
p.add_argument("--max-tokens", type=float, default=None, help="cap per shard (for quick tests)")
p.add_argument("--val-docs", type=int, default=10000)
p.add_argument("--train-tokenizer", action="store_true")
p.add_argument("--vocab", type=int, default=16384)
p.add_argument("--tokenizer-chars", type=float, default=4e8)
p.add_argument("--raw", default="raw")
p.add_argument("--out", default="data")
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()

out = Path(a.out)
if a.train_tokenizer:
    t0 = time.time()
    tok = Tokenizer.train(iter_texts(download(TRAIN_SHARDS[0], a.raw)), a.vocab, max_chars=int(a.tokenizer_chars), verbose=True)
    tok.save("tokenizer.json")
    print(f"tokenizer: {tok.vocab_size} tokens in {time.time() - t0:.0f}s")
tok = Tokenizer.load("tokenizer.json")
mt = int(a.max_tokens) if a.max_tokens else None

f = download(VAL_SHARD, a.raw)
n = tokenize_to_bin(tok, iter_texts(f, 0, a.val_docs), out / "val.bin", threads=a.threads)
print(f"val: {n / 1e6:.1f}M tokens from {a.val_docs} documents")
for i in range(a.shards):
    t0 = time.time()
    f = download(TRAIN_SHARDS[i], a.raw)
    n = tokenize_to_bin(tok, iter_texts(f), out / f"train_{i:02d}.bin", max_tokens=mt, threads=a.threads)
    print(f"train_{i:02d}: {n / 1e6:.0f}M tokens in {time.time() - t0:.0f}s")
