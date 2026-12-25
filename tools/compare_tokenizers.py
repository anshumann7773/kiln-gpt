"""How many bytes of text each token covers (more = shorter sequences = cheaper).
Compares our 16k tokenizer with GPT-2's (50k) and GPT-4's (100k) on 2,000
validation documents that the tokenizer never saw."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import tiktoken

from kiln.data import VAL_SHARD, download, iter_texts
from kiln.tokenizer import Tokenizer

texts = list(iter_texts(download(VAL_SHARD, "raw"), 20000, 22000))
nbytes = sum(len(t.encode()) for t in texts)
res = {}
for name, enc in [("kiln (16,384)", Tokenizer.load("tokenizer.json")), ("GPT-2 (50,257)", tiktoken.get_encoding("gpt2")),
                  ("GPT-4 (100,277)", tiktoken.get_encoding("cl100k_base"))]:
    n = sum(len(x) for x in enc.encode_batch(texts))
    res[name] = nbytes / n
    print(f"{name:18s} {nbytes / n:.2f} bytes per token")
Path("results/tokenizers.json").write_text(json.dumps(res, indent=1))
