"""Tokenizer: loaded with GPT-2's real vocabulary and merges, our encoder must produce
exactly the same ids as OpenAI's tiktoken."""
import io
import json
import urllib.request

import pytest

from minilm.bpe import count_pretokens, train_bpe_from_counts
from minilm.tokenizer import Tokenizer

TEXTS = [
    "Hello, world! This is a test.",
    "  leading spaces and trailing   ",
    "don't won't I'll we've they're it's",
    "Numbers: 3.14159, 1,000,000 and 2024-11-28.",
    "Unicode: naïve café 東京 Ελληνικά 🙂🚀 ​ zero-width",
    "line one\n\nline three\n\n\n  indented\tand\ttabs\r\n",
    "<|endoftext|>start<|endoftext|><|endoftext|>end",
    "Once upon a time, there was a little dog named Max.<|endoftext|>The end.",
]


def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@pytest.fixture(scope="module")
def gpt2():
    tiktoken = pytest.importorskip("tiktoken")
    try:
        base = "https://huggingface.co/openai-community/gpt2/resolve/main/"
        vocab_json = json.load(urllib.request.urlopen(base + "vocab.json", timeout=30))
        merges_txt = urllib.request.urlopen(base + "merges.txt", timeout=30).read().decode()
        ref = tiktoken.get_encoding("gpt2")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"needs network to fetch GPT-2 files: {e}")
    dec = _bytes_to_unicode()
    to_bytes = lambda s: bytes(dec[c] for c in s)
    vocab = {i: to_bytes(s) for s, i in vocab_json.items()}
    merges = [tuple(to_bytes(x) for x in line.split(" ")) for line in merges_txt.splitlines()[1:] if line]
    return Tokenizer(vocab, merges, ["<|endoftext|>"]), ref


@pytest.mark.parametrize("text", TEXTS)
def test_matches_tiktoken(gpt2, text):
    ours, ref = gpt2
    assert ours.encode(text) == ref.encode(text, allowed_special={"<|endoftext|>"})


@pytest.mark.parametrize("text", TEXTS)
def test_roundtrip(gpt2, text):
    ours, _ = gpt2
    assert ours.decode(ours.encode(text)) == text


def test_encode_iterable_equals_encode(gpt2):
    ours, _ = gpt2
    text = "".join(TEXTS) * 5 + "tail\n\n\n   spaced\n \nend"
    stream = io.StringIO(text)
    assert list(ours.encode_iterable(stream)) == ours.encode(text)


def test_encode_iterable_long_stretch_without_specials(gpt2):
    # > 1 MB with no special token exercises the regex-boundary flushing path
    ours, _ = gpt2
    text = ("word  \n\n spaced\tout \n" * 70000) + "<|endoftext|>after"
    chunks = [text[i : i + 997] for i in range(0, len(text), 997)]  # arbitrary cuts, even mid-token
    assert list(ours.encode_iterable(chunks)) == ours.encode(text)


def test_overlapping_special_tokens():
    vocab, merges = train_bpe_from_counts(count_pretokens("hello world", []), 270, [])
    tok = Tokenizer(vocab, merges, ["<|eot|>", "<|eot|><|eot|>"])
    ids = tok.encode("a<|eot|><|eot|>b<|eot|>")
    assert tok.decode(ids) == "a<|eot|><|eot|>b<|eot|>"
    double = tok.id_of[b"<|eot|><|eot|>"]
    single = tok.id_of[b"<|eot|>"]
    assert ids.count(double) == 1 and ids.count(single) == 1


def test_save_load_roundtrip(tmp_path):
    vocab, merges = train_bpe_from_counts(count_pretokens("the theory of the thermos " * 20, ["<|endoftext|>"]), 300, ["<|endoftext|>"])
    tok = Tokenizer(vocab, merges, ["<|endoftext|>"])
    tok.save(tmp_path / "v.json", tmp_path / "m.json")
    tok2 = Tokenizer.from_files(tmp_path / "v.json", tmp_path / "m.json", ["<|endoftext|>"])
    s = "the thermos theory<|endoftext|>ÿ\x00 bytes"
    assert tok2.encode(s) == tok.encode(s)
    assert tok2.decode(tok2.encode(s)) == s
