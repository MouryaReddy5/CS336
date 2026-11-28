import math

import pytest
import torch
import torch.nn.functional as F

from alignment.sft import (
    compute_entropy,
    get_response_log_probs,
    masked_normalize,
    sft_microbatch_train_step,
    tokenize_prompt_and_output,
)


class CharTokenizer:
    """One token per character (ids = code points), pad id 0. Enough to test masking exactly."""

    pad_token_id = 0
    eos_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]


def test_tokenize_prompt_and_output_masks():
    tok = CharTokenizer()
    out = tokenize_prompt_and_output(["ab", "abcd"], ["XYZ", "W"], tok)
    # Sequences: "abXYZ" (len 5) and "abcdW" (len 5) -> shifted length 4.
    assert out["input_ids"].tolist() == [[97, 98, 88, 89], [97, 98, 99, 100]]
    assert out["labels"].tolist() == [[98, 88, 89, 90], [98, 99, 100, 87]]
    # Mask is True exactly where the label is a response token.
    assert out["response_mask"].tolist() == [[False, True, True, True], [False, False, False, True]]


def test_tokenize_prompt_and_output_padding_is_masked():
    tok = CharTokenizer()
    out = tokenize_prompt_and_output(["a", "abcdef"], ["B", "C"], tok)
    # "aB" padded to length 7 -> labels [B, 0, 0, 0, 0, 0]
    assert out["labels"][0].tolist() == [66, 0, 0, 0, 0, 0]
    assert out["response_mask"][0].tolist() == [True, False, False, False, False, False]
    assert out["response_mask"][1].tolist() == [False] * 5 + [True]
    for k in ("input_ids", "labels", "response_mask"):
        assert out[k].shape == (2, 6)


def test_tokenize_with_real_tokenizer_mask_covers_response():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not cached")
    prompt, response = "Assistant: <think>", " 2 + 2 = 4 </think> <answer> 4 </answer>"
    out = tokenize_prompt_and_output([prompt], [response], tok)
    resp_ids = out["labels"][0][out["response_mask"][0]].tolist()
    assert tok.decode(resp_ids) == response
    # Tokenizing separately must agree with tokenizing the joined string here.
    assert tok.encode(prompt) + tok.encode(response) == tok.encode(prompt + response)


def test_compute_entropy_matches_brute_force():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 11) * 4
    p = torch.softmax(logits, -1)
    brute = -(p * torch.log(p)).sum(-1)
    torch.testing.assert_close(compute_entropy(logits), brute, rtol=1e-5, atol=1e-5)


def test_compute_entropy_extremes():
    uniform = torch.zeros(1, 7)
    torch.testing.assert_close(compute_entropy(uniform), torch.tensor([math.log(7)]))
    # One huge logit: entropy ~0 and finite (no log(0) = -inf * 0 = NaN).
    peaked = torch.tensor([[1e4, 0.0, -1e4]])
    h = compute_entropy(peaked)
    assert torch.isfinite(h).all() and h.item() < 1e-6


def _tiny_model():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen2Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def test_get_response_log_probs_matches_cross_entropy():
    model = _tiny_model()
    input_ids = torch.randint(0, 50, (2, 9))
    labels = torch.randint(0, 50, (2, 9))
    out = get_response_log_probs(model, input_ids, labels, return_token_entropy=True)
    logits = model(input_ids).logits
    expected = -F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    torch.testing.assert_close(out["log_probs"], expected, rtol=1e-5, atol=1e-5)
    # And against an explicit log-softmax gather.
    gathered = torch.log_softmax(logits, -1).gather(-1, labels[..., None])[..., 0]
    torch.testing.assert_close(out["log_probs"], gathered, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out["token_entropy"], compute_entropy(logits), rtol=1e-5, atol=1e-5)
    assert out["log_probs"].requires_grad and not out["token_entropy"].requires_grad


def test_masked_normalize():
    t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m = torch.tensor([[True, False, True], [False, False, True]])
    assert masked_normalize(t, m, 2.0).item() == pytest.approx((1 + 3 + 6) / 2)
    torch.testing.assert_close(masked_normalize(t, m, 2.0, dim=-1), torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(masked_normalize(t, m, 1.0, dim=0), torch.tensor([1.0, 0.0, 9.0]))
    # Masked-out NaN/inf must not leak.
    t2 = torch.tensor([[1.0, float("nan"), float("inf")]])
    m2 = torch.tensor([[True, False, False]])
    assert masked_normalize(t2, m2, 1.0).item() == 1.0


def test_sft_microbatch_train_step_value_and_grad():
    torch.manual_seed(0)
    logp = (-torch.rand(2, 4)).requires_grad_()
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    loss, meta = sft_microbatch_train_step(logp, mask, gradient_accumulation_steps=4, normalize_constant=2.0)
    expected = -((logp * mask).sum(-1) / 2.0).mean() / 4
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    # d loss / d logp = -mask / (normalize_constant * batch * grad_accum)
    torch.testing.assert_close(logp.grad, -mask.float() / (2.0 * 2 * 4))
    assert meta["num_response_tokens"].item() == 6


def test_gradient_accumulation_equals_full_batch():
    """Two microbatches with grad_accum=2 give the same gradient as one batch of both."""
    model = _tiny_model()
    ids = torch.randint(0, 50, (4, 8))
    labels = torch.randint(0, 50, (4, 8))
    mask = torch.rand(4, 8) > 0.3

    def grads(chunks):
        model.zero_grad()
        for sl in chunks:
            lp = get_response_log_probs(model, ids[sl], labels[sl])["log_probs"]
            sft_microbatch_train_step(lp, mask[sl], gradient_accumulation_steps=len(chunks))
        return [p.grad.clone() for p in model.parameters()]

    full = grads([slice(0, 4)])
    accum = grads([slice(0, 2), slice(2, 4)])
    for a, b in zip(full, accum):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_chunked_log_probs_match_and_backprop_identically():
    """Chunking the output layer (with checkpointing) changes neither values nor gradients."""
    model = _tiny_model()
    ids = torch.randint(0, 50, (3, 7))
    labels = torch.randint(0, 50, (3, 7))

    def run(chunk):
        model.zero_grad()
        out = get_response_log_probs(model, ids, labels, return_token_entropy=True, chunk_tokens=chunk)
        out["log_probs"].sum().backward()
        return out, [p.grad.clone() for p in model.parameters()]

    (one, g1), (many, g2) = run(10_000), run(5)  # 21 positions: one chunk vs five chunks
    torch.testing.assert_close(one["log_probs"], many["log_probs"])
    torch.testing.assert_close(one["token_entropy"], many["token_entropy"])
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
