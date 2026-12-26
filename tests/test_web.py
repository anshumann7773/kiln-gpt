"""The browser engine (web/engine.js) must match PyTorch: same tokens, same
logits (up to 8-bit rounding, which PyTorch here applies too)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from export import dequantize_model
from kiln.model import GPT, GPTConfig
from kiln.tokenizer import Tokenizer

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

TEXTS = ["Hello world! The quick brown fox.", "  spaces\n\n\ttabs and 12345 numbers, naïve café 🙂",
         "It's you're we'll I'd: don't (stop) [now] {ok} IT'S We'LL", "नमस्ते दुनिया 日本語 ok...", "a\r\nb\n\n\n   c"]

NODE = """
import {Model, loadWasm} from '%s';
import fs from 'fs';
const buf = fs.readFileSync(process.argv[2]);
const wasm = process.argv[5] === 'wasm' ? await loadWasm(fs.readFileSync(process.argv[6])) : null;
if (process.argv[5] === 'wasm' && !wasm) throw new Error('wasm failed');
const m = new Model(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), wasm);
const texts = JSON.parse(fs.readFileSync(process.argv[3]));
const ids = texts.map(t => m.tok.encode(t));
const seq = JSON.parse(fs.readFileSync(process.argv[4]));
const logits = [];
for (const t of seq) logits.push(Array.from(m.step(t)));
process.stdout.write(JSON.stringify({ids, logits, decoded: ids.map(i => m.tok.decode(i))}));
"""


@pytest.mark.parametrize("backend", ["js", "wasm"])
def test_engine_matches_pytorch(tmp_path, backend):
    tok = Tokenizer.load(ROOT / "tokenizer.json")
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=tok.vocab_size, seq_len=64, n_layer=2, n_head=4, n_embd=64)
    m = GPT(cfg)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.normal_(std=0.05 if "wte" not in n else 1.0)
    torch.save(dict(model=m.state_dict(), config=cfg.to_dict()), tmp_path / "m.pt")
    subprocess.run([sys.executable, str(ROOT / "export.py"), "--model", str(tmp_path / "m.pt"), "--out", str(tmp_path / "m.bin"),
                    "--tokenizer", str(ROOT / "tokenizer.json")], check=True, cwd=ROOT)
    seq = tok.encode("The mitochondria is the powerhouse of the cell, and")[:30]
    (tmp_path / "t.json").write_text(json.dumps(TEXTS))
    (tmp_path / "s.json").write_text(json.dumps(seq))
    (tmp_path / "run.mjs").write_text(NODE % (ROOT / "web" / "engine.js").as_uri())
    out = subprocess.run(["node", str(tmp_path / "run.mjs"), str(tmp_path / "m.bin"), str(tmp_path / "t.json"),
                          str(tmp_path / "s.json"), backend, str(ROOT / "web" / "kernel.wasm")], check=True, capture_output=True, text=True).stdout
    r = json.loads(out)
    assert r["ids"] == [tok.encode(t) for t in TEXTS]
    assert r["decoded"] == TEXTS
    ref = dequantize_model(m).eval().logits(torch.tensor([seq]))[0]
    js = torch.tensor(r["logits"])
    assert (js - ref).abs().max() < 2e-3
    assert (js.argmax(-1) == ref.argmax(-1)).all()
