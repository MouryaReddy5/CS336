"""A decoder-only Transformer language model built from basic tensor ops.

Only nn.Module / nn.Parameter and tensor math are used: no nn.Linear, nn.Embedding,
nn.LayerNorm, F.scaled_dot_product_attention or F.softmax. Architecture follows modern
LLaMA-style models: pre-norm blocks, RMSNorm, rotary position embeddings (RoPE) and a
SwiGLU feed-forward network, with no biases.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def trunc_normal_(t: Tensor, std: float) -> Tensor:
    return nn.init.trunc_normal_(t, mean=0.0, std=std, a=-3 * std, b=3 * std)


class Linear(nn.Module):
    """y = x W^T, weight stored as (out, in). Init N(0, 2/(in+out)) truncated at 3 sigma."""

    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        trunc_normal_(self.weight, math.sqrt(2.0 / (in_features + out_features)))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.T


class Embedding(nn.Module):
    """Lookup table (vocab, d_model). Init N(0, 1) truncated at 3."""

    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        trunc_normal_(self.weight, 1.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * g. Computed in float32 for stability, cast back after."""

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def silu(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """FFN(x) = W2 (SiLU(W1 x) * W3 x)  (Shazeer, 2020)."""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class RotaryEmbedding(nn.Module):
    """RoPE (Su et al., 2021). Rotates each adjacent pair (x[2k], x[2k+1]) by angle
    pos * theta^(-2k/d). Because the same rotation is applied to queries and keys,
    q_m . k_n depends only on the offset m - n. cos/sin tables are buffers, not parameters."""

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        # built in float64 on the CPU (MPS has no float64), then moved to the device
        inv_freq = theta ** (-torch.arange(0, d_k, 2, dtype=torch.float64) / d_k)
        angles = torch.arange(max_seq_len, dtype=torch.float64)[:, None] * inv_freq[None]
        self.register_buffer("cos", angles.cos().float().to(device), persistent=False)
        self.register_buffer("sin", angles.sin().float().to(device), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        cos = self.cos[token_positions]  # (..., seq, d_k/2)
        sin = self.sin[token_positions]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2).to(x.dtype)


def softmax(x: Tensor, dim: int) -> Tensor:
    """Subtract the max first so exp() never overflows."""
    x = x - x.amax(dim=dim, keepdim=True)
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    """softmax(q k^T / sqrt(d_k)) v. `mask` is boolean, True = may attend."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return softmax(scores, dim=-1) @ v


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: RotaryEmbedding | None = None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.d_k = num_heads, d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        self.rope = rope

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        *batch, T, D = x.shape
        split = lambda t: t.view(*batch, T, self.h, self.d_k).transpose(-3, -2)  # (..., h, T, d_k)
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(T, device=x.device)
            q, k = self.rope(q, token_positions), self.rope(k, token_positions)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        y = scaled_dot_product_attention(q, k, v, causal)
        return self.output_proj(y.transpose(-3, -2).reshape(*batch, T, D))


class TransformerBlock(nn.Module):
    """Pre-norm block: x + Attn(Norm(x)), then + FFN(Norm(x))."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RotaryEmbedding, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.ln1(x), token_positions)
        return x + self.ffn(self.ln2(x))


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        rope = RotaryEmbedding(rope_theta, d_model // num_heads, context_length, device)
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, rope, device, dtype) for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(self, token_ids: Tensor) -> Tensor:
        """(batch, seq) int ids -> (batch, seq, vocab) unnormalized logits."""
        x = self.token_embeddings(token_ids)
        pos = torch.arange(token_ids.shape[-1], device=token_ids.device)
        for layer in self.layers:
            x = layer(x, pos)
        return self.lm_head(self.ln_final(x))

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.token_embeddings.weight.numel() if non_embedding else n

    @torch.no_grad()
    def generate(
        self,
        prompt: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        eos_id: int | None = None,
    ) -> Tensor:
        """Sample a continuation of a 1-D prompt with temperature and nucleus (top-p) sampling."""
        ids = prompt
        for _ in range(max_new_tokens):
            logits = self(ids[-self.context_length:][None])[0, -1]
            if temperature == 0:
                nxt = logits.argmax()
            else:
                probs = softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = probs.sort(descending=True)
                    keep = sp.cumsum(0) - sp < top_p  # smallest prefix with mass >= top_p
                    probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
                    probs = probs / probs.sum()
                nxt = torch.multinomial(probs, 1)[0]
            ids = torch.cat([ids, nxt[None]])
            if eos_id is not None and nxt.item() == eos_id:
                break
        return ids
