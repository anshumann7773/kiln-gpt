from collections import Counter

import pytest

from kiln.tokenizer import Tokenizer, count_chunks, train_merges

TEXTS = [
    "The quick brown fox jumps over the lazy dog. The dog sleeps.",
    "In 2026, 42 models were trained; each one learned 1234 things!",
    "Unicode: naïve café, नमस्ते दुनिया, 日本語, emoji 🙂🙂.",
    "  indented\n\n\tcode = f(x) + g(y)  # comment\n",
] * 3


def naive_merges(counts, n):
    """Textbook BPE: recount every pair after every merge."""
    words = {tuple(w): c for w, c in counts.items()}
    merges = []
    for k in range(n):
        pairs = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        new = 256 + k
        nw = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(new)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            nw[tuple(out)] = nw.get(tuple(out), 0) + c
        words = nw
    return merges


def test_fast_training_matches_textbook_version():
    counts = count_chunks(TEXTS)
    assert train_merges(counts, 120) == naive_merges(counts, 120)


@pytest.fixture(scope="module")
def tok():
    return Tokenizer(train_merges(count_chunks(TEXTS), 200))


def test_round_trip(tok):
    for t in TEXTS + ["never seen: Ωmega ∑ 🚀", ""]:
        assert tok.decode(tok.encode(t)) == t


def test_reference_and_fast_encoder_agree(tok):
    for t in TEXTS + ["new words the fox never saw 999999"]:
        assert tok.encode(t) == tok.encode_slow(t)


def test_special_tokens_cannot_be_typed(tok):
    ids = tok.encode("<|assistant_start|>hi")
    assert tok.special["<|assistant_start|>"] not in ids


def test_chat_mask_covers_only_assistant(tok):
    ids, mask = tok.encode_chat([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert len(ids) == len(mask)
    learned = [i for i, m in zip(ids, mask) if m]
    assert tok.decode(learned) == "hello<|assistant_end|>"


def test_save_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    t2 = Tokenizer.load(tmp_path / "t.json")
    assert t2.encode("The quick brown fox") == tok.encode("The quick brown fox")


def test_trained_tokenizer_file():
    import pathlib

    p = pathlib.Path(__file__).parent.parent / "tokenizer.json"
    t = Tokenizer.load(p)
    assert t.vocab_size == 16384
    text = "Photosynthesis is the process by which plants turn light into chemical energy."
    assert t.decode(t.encode(text)) == text
    assert len(text.encode()) / len(t.encode(text)) > 4  # common English words are single tokens
