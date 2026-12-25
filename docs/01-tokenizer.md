# 1. The tokenizer

A language model reads numbers, not letters. The tokenizer decides which
pieces of text get their own number. Kiln's is a byte-level BPE tokenizer
(the kind GPT-2 and GPT-4 use), trained from scratch in `kiln/tokenizer.py`.

## How it learns

1. Cut the text into chunks with a regular expression: words with their
   leading space, numbers of at most two digits, punctuation, runs of spaces.
   A merge can then never glue the end of one word to the start of the next.
2. Start with 256 tokens, one per possible byte. Any text in any language can
   be written with them, so there is never an "unknown word".
3. Count every pair of neighbouring tokens across all chunks. The most common
   pair becomes a new token. Repeat until the vocabulary has 16,384 entries.

Recounting all pairs after every merge is too slow for 16,000 merges, so
`train_merges` keeps the counts up to date and only touches the chunks that
contain the pair just merged, with a heap to find the next most common pair.
`tests/test_tokenizer.py` checks that it learns exactly the same merges as the
textbook version.

Training on 400 million characters of FineWeb-Edu takes about 3 minutes on one
CPU core.

## Fast encoding

Tokenizing two billion characters in plain Python would take hours. The learned
merges are handed to OpenAI's `tiktoken` library, which runs the same
algorithm in Rust. A test checks that our own slow encoder and tiktoken give
identical tokens.

## Chat tokens

Five extra tokens mark the structure of a conversation: `<|bos|>`,
`<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`.
They can never come out of ordinary text, so typing the string
`<|assistant_start|>` into the chat does not fool the model.

## Why 16,384 tokens

The token table costs `vocabulary x width` parameters twice (input and
output). With 16k tokens and width 512 that is 17M parameters, a third of the
model. GPT-2's 50k vocabulary would have taken more than the whole
transformer. Fewer tokens mean slightly longer sequences; the numbers are in
[results](05-results.md).
