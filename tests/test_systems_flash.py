"""FlashAttention-2 (PyTorch tiles and Metal kernels) against reference attention: outputs,
logsumexp and gradients, causal and non-causal, sizes that are not multiples of the tile size."""
import math

import pytest
import torch
import torch.nn.functional as F

from systems.attention import naive_attention
from systems.flash_attention import FlashAttention2, flash_attention_torch

MPS = torch.backends.mps.is_available()

# (batch dims, Nq, Nk, d). Odd sizes check the partial last tiles; Nq != Nk checks that query
# and key tiling are independent.
SHAPES = [((2,), 64, 64, 32), ((3,), 100, 100, 64), ((2,), 37, 53, 16), ((1, 2), 129, 70, 64),
          ((2,), 200, 200, 128), ((1,), 1, 1, 8)]


def _inputs(lead, nq, nk, d, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda n: torch.randn(*lead, n, d, generator=g).to(device).requires_grad_()
    return mk(nq), mk(nk), mk(nk), torch.randn(*lead, nq, d, generator=g).to(device)


def _reference(q, k, v, do, causal):
    # float64 on CPU, so the reference error is negligible next to the float32 under test
    q64, k64, v64 = (t.detach().cpu().double().requires_grad_() for t in (q, k, v))
    o = naive_attention(q64, k64, v64, causal)
    o.backward(do.cpu().double())
    s = q64 @ k64.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if causal:
        s = s.masked_fill(~torch.ones_like(s, dtype=torch.bool).tril(), float("-inf"))
    return o.detach(), s.logsumexp(-1).detach(), q64.grad, k64.grad, v64.grad


def _check(o, lse, grads, ref, atol=1e-5):
    o_ref, lse_ref, *g_ref = ref
    assert torch.allclose(o.cpu().double(), o_ref, atol=atol, rtol=1e-4)
    assert torch.allclose(lse.cpu().double(), lse_ref, atol=atol, rtol=1e-4)
    for g, gr, name in zip(grads, g_ref, "qkv"):
        assert torch.allclose(g.cpu().double(), gr, atol=atol, rtol=1e-4), f"d{name}"


def test_naive_attention_matches_sdpa():
    q, k, v, _ = _inputs((2, 3), 50, 50, 16, "cpu")
    for causal in (False, True):
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        assert torch.allclose(naive_attention(q, k, v, causal), ref, atol=1e-6)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("tiles", [(16, 16), (32, 16), (64, 64)])
def test_flash_torch(shape, causal, tiles):
    # Causal with Nq != Nk is well defined under the top-left convention: every query sees key 0.
    q, k, v, do = _inputs(*shape, "cpu")
    o, lse = FlashAttention2.apply(q, k, v, causal, *tiles)
    o.backward(do)
    _check(o, lse, (q.grad, k.grad, v.grad), _reference(q, k, v, do, causal))


def test_flash_torch_saves_no_quadratic_tensors():
    """The point of the algorithm: autograd keeps only Q, K, V, O and L, all O(N d)."""
    q, k, v, _ = _inputs((2,), 256, 256, 32, "cpu")
    o = flash_attention_torch(q, k, v, True)
    saved = o.grad_fn.saved_tensors
    assert len(saved) == 5
    assert all(t.numel() <= 2 * 256 * 32 for t in saved)


def test_flash_torch_bf16_inputs():
    """Low-precision inputs are accumulated in float32; output keeps the input dtype."""
    q, k, v, do = _inputs((2,), 70, 70, 32, "cpu")
    qb, kb, vb = (t.detach().bfloat16().requires_grad_() for t in (q, k, v))
    o = flash_attention_torch(qb, kb, vb, True)
    assert o.dtype == torch.bfloat16
    ref = naive_attention(qb.float(), kb.float(), vb.float(), True)
    assert (o.float() - ref).abs().max() < 2e-2


@pytest.mark.skipif(not MPS, reason="needs an Apple-silicon GPU")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES + [((2, 4), 513, 513, 64), ((1,), 300, 1000, 32)])
def test_flash_metal(shape, causal):
    from systems.flash_metal import FlashAttention2Metal

    q, k, v, do = _inputs(*shape, "mps")
    o, lse = FlashAttention2Metal.apply(q, k, v, causal)
    o.backward(do)
    _check(o, lse, (q.grad, k.grad, v.grad), _reference(q, k, v, do, causal))


@pytest.mark.skipif(not MPS, reason="needs an Apple-silicon GPU")
def test_flash_metal_matches_torch_version_and_non_contiguous():
    """Same numbers as the PyTorch tiles, including for (B, T, H, d) inputs transposed to
    (B, H, T, d), which are not contiguous."""
    from systems.flash_metal import flash_attention_metal

    x = torch.randn(2, 77, 4, 32, device="mps")
    q = k = v = x.transpose(1, 2)
    a = flash_attention_metal(q, k, v, True)
    b = flash_attention_torch(q, k, v, True)
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.skipif(not MPS, reason="needs an Apple-silicon GPU")
def test_flash_metal_rejects_unsupported_inputs():
    from systems.flash_metal import flash_attention_metal

    x = torch.randn(1, 8, 16, device="mps")
    with pytest.raises(ValueError):
        flash_attention_metal(x.half(), x.half(), x.half())
    with pytest.raises(ValueError):
        flash_attention_metal(x.cpu(), x.cpu(), x.cpu())
    y = torch.randn(1, 8, 256, device="mps")
    with pytest.raises(ValueError):
        flash_attention_metal(y, y, y)
