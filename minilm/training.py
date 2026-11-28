"""Loss, optimizer, learning-rate schedule, gradient clipping, data loading, checkpoints."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable
from typing import IO, BinaryIO

import numpy as np
import torch
from torch import Tensor


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean of -log softmax(logits)[target], via log-sum-exp so large logits don't overflow."""
    logits = logits.float()
    m = logits.amax(dim=-1, keepdim=True)
    lse = (logits - m).exp().sum(dim=-1).log() + m.squeeze(-1)
    picked = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (lse - picked).mean()


class AdamW(torch.optim.Optimizer):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019), Algorithm 2.

    p <- p - lr * wd * p                      (decay uses the pre-update weights)
    m <- b1 m + (1-b1) g,  v <- b2 v + (1-b2) g^2
    p <- p - lr * m_hat / (sqrt(v_hat) + eps),  m_hat = m/(1-b1^t), v_hat = v/(1-b2^t)

    Decay is "decoupled": it shrinks weights directly instead of being added to the
    gradient, so Adam's per-parameter scaling doesn't weaken it for large-gradient weights.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"invalid learning rate {lr}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t, m, v, g = state["t"], state["m"], state["v"], p.grad
                p.mul_(1 - lr * wd)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (v.sqrt() / math.sqrt(1 - b2**t)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / (1 - b1**t))
        return loss


def lr_cosine_schedule(t: int, lr_max: float, lr_min: float, warmup_iters: int, cosine_iters: int) -> float:
    """Linear warmup to lr_max, cosine decay to lr_min at `cosine_iters`, then flat."""
    if t < warmup_iters:
        return t / warmup_iters * lr_max
    if t <= cosine_iters:
        frac = (t - warmup_iters) / (cosine_iters - warmup_iters)
        return lr_min + 0.5 * (1 + math.cos(math.pi * frac)) * (lr_max - lr_min)
    return lr_min


@torch.no_grad()
def clip_grad_norm(params: Iterable[torch.nn.Parameter], max_norm: float, eps: float = 1e-6) -> float:
    """Scale all gradients together so their global L2 norm is at most max_norm."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.sqrt(sum(g.float().pow(2).sum() for g in grads))
    if total > max_norm:
        scale = max_norm / (total + eps)
        for g in grads:
            g.mul_(scale)
    return total.item()


def get_batch(data: np.ndarray, batch_size: int, context_length: int, device: str | torch.device) -> tuple[Tensor, Tensor]:
    """Sample random windows from a 1-D token array (works on np.memmap without loading it).
    Returns inputs x and targets y = x shifted left by one."""
    starts = np.random.randint(0, len(data) - context_length, size=batch_size)
    x = np.stack([data[s : s + context_length] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + 1 + context_length] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int,
                    out: str | os.PathLike | BinaryIO | IO[bytes]) -> None:
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration}, out)


def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None) -> int:
    ckpt = torch.load(src, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["iteration"]
