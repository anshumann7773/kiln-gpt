import pytest
import torch

from kiln.model import GPT, GPTConfig
from kiln.muon import orthogonalize


def small(**kw):
    return GPTConfig(vocab_size=97, seq_len=64, n_layer=2, n_head=4, n_embd=32, **kw)


@pytest.mark.parametrize("cfg", [small(), GPTConfig.gpt2(vocab_size=97, seq_len=64, n_layer=2, n_head=4, n_embd=32)])
def test_cache_gives_same_logits_as_full_pass(cfg):
    torch.manual_seed(0)
    m = GPT(cfg).eval()
    for p in m.parameters():  # the modern design starts with zero output layers; make it non-trivial
        torch.nn.init.normal_(p, std=0.1)
    idx = torch.randint(0, 97, (1, 20))
    full = m.logits(idx)
    cache = m.new_cache(1)
    part = [m.logits(idx[:, :7], cache, 0)]  # prompt
    part.append(m.logits(idx[:, 7:12], cache, 7))  # several tokens after a prefix
    for t in range(12, 20):  # one at a time
        part.append(m.logits(idx[:, t : t + 1], cache, t))
    assert torch.allclose(torch.cat(part, 1), full, atol=1e-5)


def test_causal():
    torch.manual_seed(0)
    m = GPT(small()).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.1)
    a = torch.randint(0, 97, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 97
    assert torch.allclose(m.logits(a)[:, :10], m.logits(b)[:, :10], atol=1e-6)


def test_tied_shares_table():
    m = GPT(GPTConfig.gpt2(vocab_size=97, seq_len=64, n_layer=1, n_head=2, n_embd=16))
    assert m.lm_head.weight is m.wte.weight


def test_learns_a_pattern():
    torch.manual_seed(0)
    m = GPT(small())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    seq = torch.arange(64).remainder(10).unsqueeze(0).repeat(4, 1)
    for _ in range(150):
        loss = m(seq[:, :-1], seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_orthogonalize_flattens_singular_values():
    torch.manual_seed(0)
    g = torch.randn(64, 32) @ torch.diag(torch.logspace(-1, 1, 32))  # condition number 100
    s = torch.linalg.svdvals(orthogonalize(g))
    assert s.max() < 1.25 and s.min() > 0.5  # roughly 1 (Muon's iteration is deliberately inexact), not 0.1 .. 10


def test_generate_stops_and_reports_probabilities():
    torch.manual_seed(0)
    m = GPT(small()).eval()
    out = list(m.generate([1, 2, 3], 10, temperature=0))
    assert len(out) == 10
    tok, p, top = out[0]
    assert top[0][0] == tok and abs(top[0][1] - p) < 1e-6
