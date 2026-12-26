# Kiln

A small ChatGPT built from scratch: my own tokenizer, my own GPT, my own
training code, trained for four hours on one NVIDIA T4 (the GPU Colab also
offers for free), and a chat page that runs the model in your browser with no
server.

**[Chat with Kiln in your browser](https://anshumann7773.github.io/kiln-gpt/)**
(downloads 42 MB once, then runs on your computer)

![Kiln's chat page: every word coloured by how sure the model was](docs/img/chat.png)

Built after Andrej Karpathy's lecture
[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY),
then taken further: an own tokenizer, the modern changes measured one by one
against the lecture's GPT-2 design, chat tuning, benchmarks, and an inference
engine written for the browser.

## Results

| | |
|---|---|
| Model | 42M parameters, 8 layers, context 1,024 |
| Pre-training | 400M tokens of FineWeb-Edu, 2 hours on one T4, 55k tokens/s |
| Validation | 1.085 bits per byte |
| Chat tuning | 114M tokens of conversations, 1 hour 50 minutes |
| In the browser | 42 MB with 8-bit weights, costing 0.03% in quality |

| Model | Parameters | HellaSwag | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|
| Kiln (chat) | 42M | 26.0% | 35.1% | 24.4% |
| Kiln (pre-trained) | 42M | 26.0% | 36.4% | 21.9% |
| OpenAI GPT-2 small | 124M | 29.8% | 38.5% | 23.1% |
| Random guess | | 25.0% | 25.0% | 25.0% |

**The upgrade ladder.** Starting from the lecture's GPT-2 design and turning on
one modern change at a time, with the same layers, data and training time, the
final design reaches **30% lower loss**. Most of that comes from how training starts and
proceeds (zero-init, a separate output table, capped logits, the Muon
optimiser), not from the architecture.

![Upgrade ladder: validation loss for each step](docs/ablations.svg)

What it sounds like: fluent, assistant-shaped English that often starts with
the right fact and then drifts into confident nonsense. That is honest for 42M
parameters; the page shows every word's probability, so you can watch the
model being unsure. All numbers, the full ladder and the caveats:
[docs/05-results.md](docs/05-results.md).

## How it works

| | What | Code | Notes |
|---|---|---|---|
| 1 | Byte-level BPE tokenizer, 16,384 tokens, trained on 400M characters | `kiln/tokenizer.py` | [docs/01](docs/01-tokenizer.md) |
| 2 | GPT with switches: GPT-2 design or Kiln's (RoPE, RMSNorm, QK-norm, ReLU², untied, softcap, Muon) | `kiln/model.py`, `kiln/muon.py`, `train.py` | [docs/02](docs/02-the-model.md) |
| 3 | Chat tuning on conversations, loss only on the assistant's words | `sft.py` | [docs/03](docs/03-chat-tuning.md) |
| 4 | 8-bit export, JavaScript + WebAssembly SIMD engine, chat page | `export.py`, `web/` | [docs/04](docs/04-in-the-browser.md) |
| 5 | Benchmarks and the ladder | `evaluate.py`, `colab/` | [docs/05](docs/05-results.md) |

## Run it yourself

```bash
pip install -r requirements.txt
# talk to the trained model (download kiln-chat.pt from the release)
python chat.py --model kiln-chat.pt
# train from zero on a T4 (Colab): data, then pre-training, then the rest
bash colab/setup.sh && bash colab/main.sh && bash colab/finish.sh
# tests: tokenizer, model, and the browser engine against PyTorch
pytest
```

The trained weights, the browser file and all logs are in the
[release](https://github.com/anshumann7773/kiln-gpt/releases).

## Credits

Andrej Karpathy's "Let's build GPT" lecture and his nanoGPT and nanochat
projects, Keller Jordan's modded-nanogpt and Muon, Hugging Face's FineWeb-Edu
and SmolTalk datasets. I built this project with the help of an AI coding
assistant.

MIT licence.
