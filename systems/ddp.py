"""Data-parallel training on top of torch.distributed (A2 section 2).

Every rank holds a full copy of the model, runs forward/backward on its own slice of the
batch, and the gradients are averaged across ranks before the optimizer step. Because every
rank starts from the same parameters (broadcast from rank 0) and applies the same averaged
gradient, the copies stay identical, and the result equals single-process training on the
full batch (for a loss that is a mean over equally sized shards).

Four ways to do the averaging, from simplest to fastest:

  allreduce_gradients_naive   after backward, one all-reduce per parameter tensor
  allreduce_gradients_flat    after backward, flatten all grads into one buffer, one all-reduce
  DDPIndividualParameters     launch an async all-reduce for each parameter the moment its
                              gradient is ready (a post-accumulate-grad hook), so communication
                              overlaps the rest of the backward pass
  DDPBucketed                 the same overlap, but grads are grouped into buckets of about
                              `bucket_size_mb`, trading fewer, larger messages (less per-call
                              latency) against starting communication later

Gloo has no AVG reduction, so grads are divided by the world size and SUM-reduced.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


def broadcast_module(module: nn.Module, src: int = 0) -> None:
    """Make every rank's parameters and buffers equal to rank `src`'s."""
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            dist.broadcast(t.data, src)


def _grads(module: nn.Module) -> list[Tensor]:
    return [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]


def allreduce_gradients_naive(module: nn.Module) -> None:
    """One blocking all-reduce per parameter. Simple, but pays the per-call latency once per
    tensor (the A1 model has 9 tensors per layer) and cannot overlap with backward."""
    ws = dist.get_world_size()
    for g in _grads(module):
        dist.all_reduce(g)
        g.div_(ws)


def allreduce_gradients_flat(module: nn.Module) -> None:
    """Concatenate all gradients into one buffer and all-reduce it once. Removes the per-call
    latency of the naive version at the cost of two extra copies (flatten and unflatten)."""
    grads = _grads(module)
    if not grads:
        return
    flat = _flatten_dense_tensors(grads)
    dist.all_reduce(flat)
    flat.div_(dist.get_world_size())
    for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


class DDPIndividualParameters(nn.Module):
    """Overlaps communication with backward: each parameter's all-reduce starts as soon as its
    gradient has been accumulated, while autograd keeps computing gradients for earlier layers.

    Usage per step: loss = f(ddp(x)); loss.backward(); ddp.finish_gradient_synchronization();
    optimizer.step().
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        broadcast_module(module)
        self._pending: list[dist.Work] = []
        for p in module.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(self._on_grad_ready)

    def _on_grad_ready(self, p: Tensor) -> None:
        # Divide before launching: the buffer must not be touched while the async op owns it.
        p.grad.div_(self.world_size)
        self._pending.append(dist.all_reduce(p.grad, async_op=True))

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """Block until every launched all-reduce has finished (grads are then averaged)."""
        for work in self._pending:
            work.wait()
        self._pending.clear()


class DDPBucketed(nn.Module):
    """Overlapping DDP with gradient bucketing.

    Parameters are assigned to buckets of at most `bucket_size_mb` (a single parameter larger
    than that gets a bucket of its own) in *reverse* registration order, because backward
    produces gradients roughly from the last layer to the first; that way the first bucket to
    fill is the first one whose gradients are ready. When the last gradient of a bucket
    arrives, the bucket's gradients are flattened into one buffer and all-reduced
    asynchronously.
    """

    def __init__(self, module: nn.Module, bucket_size_mb: float):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        broadcast_module(module)

        limit = bucket_size_mb * 1024 * 1024
        self.buckets: list[list[nn.Parameter]] = []
        size = 0
        for p in reversed([p for p in module.parameters() if p.requires_grad]):
            nbytes = p.numel() * p.element_size()
            if not self.buckets or size + nbytes > limit:
                self.buckets.append([])
                size = 0
            self.buckets[-1].append(p)
            size += nbytes
        self._bucket_of = {id(p): i for i, b in enumerate(self.buckets) for p in b}
        self._ready = [0] * len(self.buckets)
        self._inflight: dict[int, tuple[dist.Work, Tensor]] = {}
        for p in module.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(self._on_grad_ready)

    def _launch(self, i: int) -> None:
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.buckets[i]]
        flat = _flatten_dense_tensors(grads)
        flat.div_(self.world_size)
        self._inflight[i] = (dist.all_reduce(flat, async_op=True), flat)

    def _on_grad_ready(self, p: Tensor) -> None:
        i = self._bucket_of[id(p)]
        self._ready[i] += 1
        if self._ready[i] == len(self.buckets[i]):
            self._launch(i)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        # A bucket can be incomplete if some parameter got no gradient this step (unused in
        # the forward pass). Its missing grads count as zero, so every rank still issues the
        # same sequence of collectives.
        for i in range(len(self.buckets)):
            if i not in self._inflight:
                self._launch(i)
        for i, (work, flat) in self._inflight.items():
            work.wait()
            bucket = self.buckets[i]
            for p, synced in zip(bucket, _unflatten_dense_tensors(flat, bucket)):
                if p.grad is None:
                    p.grad = synced.clone()
                else:
                    p.grad.copy_(synced)
        self._inflight.clear()
        self._ready = [0] * len(self.buckets)
