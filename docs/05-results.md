# 5. Results

Everything here was measured by the code in this repository on one NVIDIA T4
(Google Colab), on 26 December 2026. The raw numbers are in `results/*.json`
and the training logs in `runs/*/log.jsonl` of the
[model release](https://github.com/anshumann7773/kiln-gpt/releases).

## Pre-training

| | |
|---|---|
| Model | 8 layers, width 512, 8 heads, context 1,024, 41.9M parameters |
| Data | 400M tokens of FineWeb-Edu (one pass, nothing repeated) |
| Steps | 3,051 steps of 131,072 tokens |
| Time | 2 hours 0 minutes on one T4 |
| Speed | 55,000 tokens a second, 12.5 TFLOP/s (float16) |
| Validation | **1.085 bits per byte** on a held-out FineWeb-Edu shard (3.19 at the start) |

![Validation bits per byte during pre-training](training.svg)

Bits per byte is the loss measured per byte of text instead of per token, so it
does not depend on the tokenizer and can be compared across models with
different vocabularies.

## Multiple-choice benchmarks

The model sees the question and each possible answer and picks the answer it
finds most likely (average loss per answer token). Full validation or test sets,
same scoring code for every model (`evaluate.py`).

| Model | Parameters | HellaSwag | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|
| Random guess | | 25.0% | 25.0% | 25.0% |
| **Kiln, pre-trained** | 42M | 26.0% | 36.4% | 21.9% |
| **Kiln, chat-tuned** | 42M | 26.0% | 35.1% | 24.4% |
| OpenAI GPT-2 small | 124M | 29.8% | 38.5% | 23.1% |

Questions: HellaSwag 10,042, ARC-Easy 2,376, ARC-Challenge 1,172. With 1,172
questions one standard error is about 1.2 points, so the ARC-Challenge numbers
of all three models are indistinguishable from guessing. That set is designed to
defeat word statistics, and models of this size cannot do it.

Honest reading: on ARC-Easy, pre-trained Kiln gets within about 2 points of GPT-2 small with a
third of the parameters and two hours of a free-tier GPU. On HellaSwag (finishing
an everyday sentence sensibly) it is barely above chance; GPT-2 small, trained on
far more text, is clearly better there.

## The upgrade ladder

Same layers (6 layers, width 384), same data, same 30M training tokens, same 5
minutes each; one change turned on per row. Lower is better. The parameter count
is not quite constant: 17.3M for the GPT-2 rows, 16.9M once rotary positions
replace the position table, and 23.2M from the separate output table on.

| Step | Validation bits per byte | vs GPT-2 design |
|---|---:|---:|
| GPT-2 design from the video (AdamW, lr 6e-4) | 2.031 | |
| same, 3x learning rate | 2.075 | +2.2% |
| + rotary positions | 1.951 | -4.0% |
| + RMSNorm, normalised queries and keys | 2.038 | +0.4% |
| + squared ReLU | 2.019 | -0.6% |
| + separate output table, zero-init, capped logits | 1.637 | -19.4% |
| + Muon optimiser, warm-down = Kiln's design | **1.422** | **-30.0%** |

![Validation bits per byte for each step of the ladder](ablations.svg)

What I take from it, and what I don't:

- **The big wins are about training dynamics, not architecture.** Starting every
  block as "do nothing" (zero-init), a separate output table that starts near
  zero, capped logits, and Muon together are worth almost all of the 30%.
- **Rotary positions help on their own** (-4%).
- **RMSNorm with query/key norm did not help here**, and squared ReLU only a
  little. Their benefit in the literature is mostly stability at larger learning
  rates and longer runs; 30M tokens is too short to show it.
- **Caveats.** One seed per row, so differences under about 1% are noise.
  Short runs reward whatever learns fastest early; at a full budget the gaps
  would be smaller. The rows are cumulative, so a row measures a change *given*
  all rows above it.
- **The separate output table adds 6.3M parameters** (37% more), so part of
  its -19.4% may come from size alone. The compute per token barely changes,
  since the output layer is used either way.

## Chat tuning

| | |
|---|---|
| Data | smol-smoltalk conversations plus 600 written about Kiln itself |
| Learned from | 113.7M tokens (172,487 packed rows of 1,024; loss only on Kiln's replies) |
| Steps, time | 2,641 steps, 1 hour 50 minutes |
| Validation loss on held-out conversations | 1.750 |

## The model in the browser

| | |
|---|---|
| File | `kiln.bin`, 42.4 MB (8-bit weights, one scale per row) |
| Quality cost of 8-bit | 1.1803 → 1.1807 bits per byte (+0.03%) |

## The tokenizer

Bytes of text per token on held-out FineWeb-Edu documents (more is better):

| Tokenizer | Vocabulary | Bytes per token |
|---|---:|---:|
| **Kiln** | 16,384 | 4.27 |
| GPT-2 | 50,257 | 4.57 |
| GPT-4 (cl100k) | 100,277 | 4.68 |

With a vocabulary three times smaller than GPT-2's, Kiln's tokens are only 7%
shorter. A small vocabulary keeps the two token tables small (17M of the 42M
parameters), which matters more for a model this size.

## What it sounds like

The start of two answers from the chat page (default settings: temperature 0.7,
fixed seed `?seed=1`, the questions asked one after the other; these are the
answers in the screenshots, cut but otherwise unedited):

> **What is the capital of France?**
> The capital of France is Paris. It is called Paris, and it is the capital of
> France, known as the City of Light. The capital of France is Paris, which
> officially falls under the Paris Agreement on climate change. ...

> **What is photosynthesis?**
> Photosynthesis is a process by which plants convert sunlight into glucose and
> convert it into glucose. ...

Fluent English in the right shape of an assistant's answer, often with the
right first fact, and then confident nonsense and repetition. That is what 42M
parameters and two hours of training buy. The chat page colours every word by
how sure the model was, which makes exactly this visible.

## Two things that went wrong

- **Training was 7x too slow at first.** The new PyTorch on Colab reports
  bfloat16 as supported on the T4, which only emulates it. The first run used
  it and reached 8,000 tokens a second. Choosing float16 by the GPU's compute
  capability (below 8.0 has no real bfloat16) brought it to 55,000.
- **The first full run was lost.** Colab shuts a runtime down for inactivity
  when only a background job runs and no notebook cell is executing; the run was
  at step 1,500 of 3,814. The rerun kept one cell running for the whole time.
  Next time I would also copy checkpoints off the machine as they are written.
