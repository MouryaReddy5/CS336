"""Model and training components, each checked against PyTorch's built-in version or a
mathematical property."""
import io
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from minilm.model import (Embedding, Linear, MultiHeadSelfAttention, RMSNorm, RotaryEmbedding, SwiGLU,
                          TransformerLM, scaled_dot_product_attention, silu, softmax)
from minilm.training import (AdamW, clip_grad_norm, cross_entropy, get_batch, load_checkpoint,
                             lr_cosine_schedule, save_checkpoint)

torch.manual_seed(0)


def test_linear_and_embedding():
    lin = Linear(7, 5)
    x = torch.randn(3, 4, 7)
    assert torch.allclose(lin(x), F.linear(x, lin.weight), atol=1e-6)
    std = math.sqrt(2 / 12)
    assert lin.weight.abs().max() <= 3 * std + 1e-6
    emb = Embedding(11, 6)
    ids = torch.tensor([[0, 3, 10], [5, 5, 1]])
    assert torch.equal(emb(ids), F.embedding(ids, emb.weight))


def test_rmsnorm():
    n = RMSNorm(16)
    n.weight.data = torch.randn(16)
    x = torch.randn(2, 3, 16)
    ref = F.rms_norm(x, (16,), n.weight, eps=1e-5)
    assert torch.allclose(n(x), ref, atol=1e-5)
    assert n(x.half()).dtype == torch.float16


def test_softmax_stable_and_correct():
    x = torch.tensor([[1000.0, 1001.0, 1002.0], [-5.0, 0.0, 5.0]])
    assert torch.allclose(softmax(x, -1), torch.softmax(x, -1))
    assert torch.isfinite(softmax(x * 100, -1)).all()


def test_swiglu():
    f = SwiGLU(8, 24)
    x = torch.randn(4, 8)
    ref = (F.silu(x @ f.w1.weight.T) * (x @ f.w3.weight.T)) @ f.w2.weight.T
    assert torch.allclose(f(x), ref, atol=1e-6)
    assert torch.allclose(silu(x), F.silu(x))


def test_attention_matches_torch():
    q, k, v = torch.randn(2, 3, 9, 16), torch.randn(2, 3, 9, 16), torch.randn(2, 3, 9, 8)
    mask = torch.ones(9, 9, dtype=torch.bool).tril()
    ours = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_rope_relative_position_property():
    rope = RotaryEmbedding(10000.0, 32, 64)
    q, k = torch.randn(32), torch.randn(32)
    rot = lambda x, p: rope(x[None], torch.tensor([p]))[0]
    # norm preserved
    assert torch.allclose(rot(q, 17).norm(), q.norm(), atol=1e-5)
    # dot product depends only on the offset m - n
    d1 = rot(q, 10) @ rot(k, 4)
    d2 = rot(q, 30) @ rot(k, 24)
    assert torch.allclose(d1, d2, atol=1e-4)
    # position 0 is the identity
    assert torch.allclose(rot(q, 0), q)


def test_rope_matches_complex_formulation():
    d, T = 16, 12
    rope = RotaryEmbedding(10000.0, d, T)
    x = torch.randn(T, d)
    out = rope(x, torch.arange(T))
    freqs = 10000.0 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    angles = torch.arange(T, dtype=torch.float64)[:, None] * freqs
    xc = torch.view_as_complex(x.double().reshape(T, d // 2, 2).contiguous())
    ref = torch.view_as_real(xc * torch.polar(torch.ones_like(angles), angles)).reshape(T, d).float()
    assert torch.allclose(out, ref, atol=1e-5)


def test_attention_is_causal():
    torch.manual_seed(1)
    mha = MultiHeadSelfAttention(32, 4, RotaryEmbedding(10000.0, 8, 16))
    x = torch.randn(1, 10, 32)
    y = mha(x)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(1, 4, 32)  # change only the future
    y2 = mha(x2)
    assert torch.allclose(y[:, :6], y2[:, :6], atol=1e-6)
    assert not torch.allclose(y[:, 6:], y2[:, 6:])


def test_lm_shapes_and_param_count():
    m = TransformerLM(vocab_size=100, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64)
    logits = m(torch.randint(0, 100, (3, 16)))
    assert logits.shape == (3, 16, 100)
    per_layer = 2 * 32 + 4 * 32 * 32 + 3 * 32 * 64
    assert m.num_params(non_embedding=False) == 100 * 32 + 2 * per_layer + 32 + 32 * 100


def test_cross_entropy_matches_torch():
    logits = torch.randn(64, 50) * 30  # large logits test stability
    y = torch.randint(0, 50, (64,))
    assert torch.allclose(cross_entropy(logits, y), F.cross_entropy(logits, y), atol=1e-4)
    big = torch.tensor([[1e4, 0.0, -1e4]])
    assert torch.isfinite(cross_entropy(big, torch.tensor([2])))


def test_adamw_matches_torch():
    torch.manual_seed(3)
    w0 = torch.randn(10, 5)
    target = torch.randn(10, 5)
    def run(opt_cls):
        w = torch.nn.Parameter(w0.clone())
        opt = opt_cls([w], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
        for _ in range(100):
            opt.zero_grad()
            ((w - target) ** 2).sum().backward()
            opt.step()
        return w.detach()
    assert torch.allclose(run(AdamW), run(torch.optim.AdamW), atol=1e-6)


def test_lr_schedule():
    f = lambda t: lr_cosine_schedule(t, 1.0, 0.1, 10, 110)
    assert f(0) == 0 and f(5) == 0.5 and f(10) == 1.0
    assert math.isclose(f(60), 0.55)  # halfway through the cosine
    assert math.isclose(f(110), 0.1) and f(500) == 0.1
    assert all(f(t) >= f(t + 1) for t in range(10, 200))


def test_grad_clipping_matches_torch():
    ps1 = [torch.nn.Parameter(torch.randn(4, 4)) for _ in range(3)]
    ps2 = [torch.nn.Parameter(p.detach().clone()) for p in ps1]
    for a, b in zip(ps1, ps2):
        g = torch.randn_like(a) * 10
        a.grad, b.grad = g.clone(), g.clone()
    n1 = clip_grad_norm(ps1, 1.0)
    n2 = torch.nn.utils.clip_grad_norm_(ps2, 1.0)
    assert math.isclose(n1, n2.item(), rel_tol=1e-5)
    for a, b in zip(ps1, ps2):
        assert torch.allclose(a.grad, b.grad, atol=1e-5)
    total = torch.sqrt(sum(p.grad.pow(2).sum() for p in ps1))
    assert total <= 1.0 + 1e-4


def test_get_batch():
    data = np.arange(1000, dtype=np.uint16)
    x, y = get_batch(data, 8, 32, "cpu")
    assert x.shape == y.shape == (8, 32) and x.dtype == torch.int64
    assert torch.equal(y, x + 1)
    assert int(y.max()) < 1000


def test_checkpoint_roundtrip():
    m = TransformerLM(50, 8, 16, 1, 2, 32)
    opt = AdamW(m.parameters())
    m(torch.randint(0, 50, (2, 8))).sum().backward()
    opt.step()
    buf = io.BytesIO()
    save_checkpoint(m, opt, 7, buf)
    buf.seek(0)
    m2 = TransformerLM(50, 8, 16, 1, 2, 32)
    opt2 = AdamW(m2.parameters())
    assert load_checkpoint(buf, m2, opt2) == 7
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    assert opt2.state_dict()["state"][0]["t"] == 1


def test_model_can_overfit_a_batch():
    torch.manual_seed(0)
    m = TransformerLM(32, 16, 64, 2, 4, 128)
    opt = AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    x = torch.randint(0, 32, (4, 16))
    y = torch.roll(x, -1, dims=1)
    first = None
    for _ in range(200):
        loss = cross_entropy(m(x).flatten(0, 1), y.flatten())
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert first > 3.0 and loss.item() < 0.1


def test_generate_greedy_and_eos():
    torch.manual_seed(0)
    m = TransformerLM(20, 8, 16, 1, 2, 32).eval()
    out = m.generate(torch.tensor([1, 2, 3]), 30, temperature=0)
    assert out.shape[0] == 33  # runs past the context length using the sliding window
    again = m.generate(torch.tensor([1, 2, 3]), 30, temperature=0)
    assert torch.equal(out, again)
    eos = int(out[3])
    stopped = m.generate(torch.tensor([1, 2, 3]), 30, temperature=0, eos_id=eos)
    assert stopped.shape[0] == 4
