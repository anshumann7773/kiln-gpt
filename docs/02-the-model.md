# 2. The model, and what each change buys

`kiln/model.py` is one GPT class with switches. With all switches off it is the
GPT-2 design that Andrej Karpathy builds in "Let's build GPT"; with all on it is
Kiln. The upgrade ladder in [results](05-results.md) turns them on one at a
time, with the same model size, data and number of training tokens.

| Switch | GPT-2 (the video) | Kiln | Why it helps |
|---|---|---|---|
| Positions | a learned table of 1,024 position vectors added to the input | rotary embedding (RoPE): queries and keys are rotated by an angle that grows with position | attention then depends on the distance between two tokens, not on where they sit, and no parameters are spent on positions |
| Normalisation | LayerNorm with weights and biases | RMSNorm without weights, also once right after the token table | simpler and as good; the weights were not needed |
| Query/key norm | none | queries and keys are normalised per head | attention scores cannot blow up, so larger learning rates are safe |
| MLP | GELU | squared ReLU, `relu(x)^2` | found by search in the Primer paper; cheap and slightly better |
| Output table | shared with the input table | its own table, starting near zero | input and output tables want different things |
| Logits | as they come | `15 * tanh(logits / 15)` | stops the model from becoming over-confident early |
| Init of the last layer in each block | small random | zero | every block starts as "do nothing" and learns what to add |
| Optimiser | AdamW, cosine schedule | Muon for the weight matrices, AdamW for the tables, flat then linear warm-down | see below |

These choices follow Karpathy's own newer projects (nanochat) and Keller
Jordan's modded-nanogpt speedrun. The point of this project is to measure them
myself on a small GPU instead of copying them.

## Muon in one paragraph

A gradient step for a weight matrix tends to point mostly along a few
directions. Muon takes the momentum-averaged gradient `G = U S V^T` and replaces
it by `U V^T`, so every direction moves by the same amount. Computing an exact
SVD would be slow; five Newton-Schulz iterations (only matrix products) get
close enough. Code: `kiln/muon.py`, 40 lines.

## Size

8 layers, width 512, 8 attention heads of 64, context of 1,024 tokens, 16,384
token vocabulary. 25M parameters in the transformer blocks and 17M in the two
token tables.

## Half precision on a T4

The T4 has no bfloat16, so training uses float16 with a gradient scaler, which
multiplies the loss before the backward pass so small gradients do not round to
zero.
