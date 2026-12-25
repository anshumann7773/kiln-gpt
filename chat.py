"""Talk to the model in the terminal.

  python chat.py --model runs/chat/model.pt
  python chat.py --model runs/main/model.pt --complete "The mitochondria is"   # base model: continue text
"""

import argparse
import sys

import torch

from kiln.model import GPT, GPTConfig
from kiln.tokenizer import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tokenizer", default="tokenizer.json")
p.add_argument("--complete", help="continue this text instead of chatting")
p.add_argument("--temperature", type=float, default=0.7)
p.add_argument("--top-k", type=int, default=50)
p.add_argument("--max-new", type=int, default=300)
p.add_argument("--seed", type=int, default=None)
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer.load(a.tokenizer)
ck = torch.load(a.model, map_location=device)
model = GPT(GPTConfig(**ck["config"])).to(device).eval()
model.load_state_dict(ck["model"])
end = {tok.special["<|assistant_end|>"], tok.bos}


def stream(prompt, stop):
    out = []
    for t, _, _ in model.generate(prompt, a.max_new, a.temperature, a.top_k, stop=stop, seed=a.seed):
        if t in stop:
            break
        out.append(t)
        # print only complete UTF-8 characters
        text = tok.decode(out)
        if not text.endswith("\ufffd"):
            sys.stdout.write(text)
            sys.stdout.flush()
            out = []
    print()


if a.complete:
    sys.stdout.write(a.complete)
    stream([tok.bos] + tok.encode(a.complete), {tok.bos})
    sys.exit()

history = []
print("Kiln. Empty line to quit, /reset to forget the conversation.")
while True:
    try:
        q = input("\nyou> ").strip()
    except EOFError:
        break
    if not q:
        break
    if q == "/reset":
        history = []
        continue
    history.append({"role": "user", "content": q})
    sys.stdout.write("kiln> ")
    ids = []
    for t, _, _ in model.generate(tok.prompt_tokens(history), a.max_new, a.temperature, a.top_k, stop=end, seed=a.seed):
        if t in end:
            break
        ids.append(t)
    answer = tok.decode(ids)
    print(answer)
    history.append({"role": "assistant", "content": answer})
