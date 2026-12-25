"""Byte-level BPE tokenizer, trained from scratch.

Training is our own code (below). For turning billions of characters into
tokens we hand the learned merges to tiktoken, which runs the same algorithm in
Rust; tests/test_tokenizer.py checks that both give identical tokens.

The idea, in short:
  1. Split text into chunks with a regex (words, numbers, spaces, punctuation),
     so a merge never glues the end of one word to the start of the next.
  2. Start with the 256 possible bytes as tokens.
  3. Count every pair of neighbouring tokens; the most common pair becomes a
     new token. Repeat until the vocabulary is full.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import regex

# The split pattern of GPT-4's tokenizer, with numbers limited to 1-2 digits
# (as in nanochat): small vocabularies waste fewer tokens on rare long numbers.
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# Tokens that mark the structure of a chat. They can never come out of
# ordinary text, so a user cannot fake an "assistant" turn by typing it.
SPECIAL_TOKENS = [
    "<|bos|>",  # start of every document and every conversation
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
]


def train_merges(chunk_counts: dict[bytes, int], n_merges: int, verbose: bool = False) -> list[tuple[int, int]]:
    """Learn `n_merges` merges from a table {text chunk: how often it occurs}.

    A naive version recounts all pairs after every merge, which is far too slow
    for a big vocabulary. Here we keep the pair counts up to date and only touch
    the chunks that contain the pair being merged. A heap with lazy deletion
    finds the most frequent pair; stale heap entries are skipped when popped.
    Ties are broken by the smaller pair, so training is deterministic.
    """
    words = [list(w) for w in chunk_counts]
    freqs = list(chunk_counts.values())

    pair_count: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i, w in enumerate(words):
        f = freqs[i]
        for a, b in zip(w, w[1:]):
            pair_count[(a, b)] += f
            where[(a, b)].add(i)

    heap = [(-c, p) for p, c in pair_count.items()]
    heapq.heapify(heap)
    merges: list[tuple[int, int]] = []
    next_id = 256

    while len(merges) < n_merges and heap:
        neg, pair = heapq.heappop(heap)
        if pair_count.get(pair, 0) != -neg or -neg <= 0:
            continue  # stale entry
        merges.append(pair)
        new = next_id
        next_id += 1
        changed: dict[tuple[int, int], int] = defaultdict(int)
        for i in list(where[pair]):
            w = words[i]
            f = freqs[i]
            # Remove this word's old pairs, merge, add its new pairs.
            for a, b in zip(w, w[1:]):
                pair_count[(a, b)] -= f
                changed[(a, b)] -= f
            out = []
            j = 0
            while j < len(w):
                if j + 1 < len(w) and w[j] == pair[0] and w[j + 1] == pair[1]:
                    out.append(new)
                    j += 2
                else:
                    out.append(w[j])
                    j += 1
            words[i] = out
            for a, b in zip(out, out[1:]):
                pair_count[(a, b)] += f
                changed[(a, b)] += f
                where[(a, b)].add(i)
        del where[pair]
        pair_count.pop(pair, None)
        for p, d in changed.items():
            if d != 0 and pair_count.get(p, 0) > 0:
                heapq.heappush(heap, (-pair_count[p], p))
        if verbose and len(merges) % 1000 == 0:
            print(f"  {len(merges)} merges, last count {-neg}")
    return merges


def count_chunks(texts, max_chars: int | None = None) -> Counter:
    """Split texts with SPLIT_PATTERN and count each chunk (as UTF-8 bytes)."""
    pat = regex.compile(SPLIT_PATTERN)
    counts: Counter = Counter()
    seen = 0
    for t in texts:
        counts.update(m.encode("utf-8") for m in pat.findall(t))
        seen += len(t)
        if max_chars and seen >= max_chars:
            break
    return counts


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: 256 + i for i, m in enumerate(self.merges)}
        # bytes of every token
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        n = len(self.vocab)
        self.special = {s: n + i for i, s in enumerate(SPECIAL_TOKENS)}
        self.special_by_id = {i: s for s, i in self.special.items()}
        self.vocab_size = n + len(SPECIAL_TOKENS)
        self.bos = self.special["<|bos|>"]
        self._pat = regex.compile(SPLIT_PATTERN)
        self._fast = None

    # ---- training ---------------------------------------------------------
    @classmethod
    def train(cls, texts, vocab_size: int, max_chars: int | None = None, verbose: bool = False) -> "Tokenizer":
        counts = count_chunks(texts, max_chars)
        n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        return cls(train_merges(counts, n_merges, verbose=verbose))

    # ---- reference encoder (slow, plain Python) ---------------------------
    def _encode_chunk(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        while len(ids) > 1:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, 1 << 30))
            if best not in self.ranks:
                break
            new = self.ranks[best]
            out, j = [], 0
            while j < len(ids):
                if j + 1 < len(ids) and (ids[j], ids[j + 1]) == best:
                    out.append(new)
                    j += 2
                else:
                    out.append(ids[j])
                    j += 1
            ids = out
        return ids

    def encode_slow(self, text: str) -> list[int]:
        out: list[int] = []
        for m in self._pat.findall(text):
            out.extend(self._encode_chunk(m.encode("utf-8")))
        return out

    # ---- fast encoder (same merges, run by tiktoken) ----------------------
    def _tiktoken(self):
        if self._fast is None:
            import tiktoken

            self._fast = tiktoken.Encoding(
                name="kiln",
                pat_str=SPLIT_PATTERN,
                mergeable_ranks={b: i for i, b in enumerate(self.vocab)},
                special_tokens=self.special,
            )
        return self._fast

    def encode(self, text: str) -> list[int]:
        """Encode ordinary text. Special-token strings are treated as plain text."""
        return self._tiktoken().encode_ordinary(text)

    def encode_batch(self, texts: list[str], threads: int = 8) -> list[list[int]]:
        return self._tiktoken().encode_ordinary_batch(texts, num_threads=threads)

    def decode(self, ids) -> str:
        parts = []
        for i in ids:
            i = int(i)
            parts.append(self.special_by_id[i].encode() if i in self.special_by_id else self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_bytes(self, i: int) -> bytes:
        return self.special_by_id[i].encode() if i in self.special_by_id else self.vocab[i]

    # ---- chat format ------------------------------------------------------
    def encode_chat(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        """Tokens of a conversation and a mask: 1 where the model must learn to
        write (the assistant's words and its end marker), 0 elsewhere."""
        ids, mask = [self.bos], [0]
        for m in messages:
            if m["role"] == "user":
                part = [self.special["<|user_start|>"], *self.encode(m["content"]), self.special["<|user_end|>"]]
                ids += part
                mask += [0] * len(part)
            elif m["role"] == "assistant":
                ids.append(self.special["<|assistant_start|>"])
                mask.append(0)
                part = [*self.encode(m["content"]), self.special["<|assistant_end|>"]]
                ids += part
                mask += [1] * len(part)
            else:
                raise ValueError(f"unknown role {m['role']!r}")
        return ids, mask

    def prompt_tokens(self, messages: list[dict]) -> list[int]:
        """Tokens that ask the model for its next answer."""
        ids, _ = self.encode_chat(messages)
        return ids + [self.special["<|assistant_start|>"]]

    # ---- saving -----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"pattern": SPLIT_PATTERN, "special": SPECIAL_TOKENS, "merges": self.merges}))

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        d = json.loads(Path(path).read_text())
        assert d["pattern"] == SPLIT_PATTERN and d["special"] == SPECIAL_TOKENS
        return cls(d["merges"])
