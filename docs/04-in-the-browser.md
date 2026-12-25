# 4. Running in the browser

The chat page has no server. It downloads the model once and runs it on the
visitor's own computer.

- `export.py` stores every weight matrix as 8-bit integers with one scale per
  row. That makes the file four times smaller than float32. The cost in
  quality is measured, see [results](05-results.md).
- `web/engine.js` is the whole transformer in plain JavaScript: token lookup,
  RMSNorm, rotary positions, attention with a key/value cache, squared-ReLU MLP,
  and sampling. It also contains the BPE tokenizer.
- The one hot loop, matrix times vector, is also written in C with 128-bit SIMD
  (`web/kernel.c`) and compiled to WebAssembly: about 3x faster than the
  JavaScript version. Browsers without SIMD fall back to JavaScript.
- The model runs in a Web Worker, so the page never freezes.
- `tests/test_web.py` runs the engine in Node and checks that its tokens and
  logits match PyTorch.

## What the page shows

Every word of an answer is coloured by the probability the model gave it, from
dark ember (unsure) to white heat (sure). Clicking a word shows the five
words it considered most likely, and its attention: which earlier tokens each
of the 64 attention heads read when it wrote that word.

The conversation stays in the key/value cache between turns, so a follow-up
question only costs the new tokens, not the whole conversation again.
