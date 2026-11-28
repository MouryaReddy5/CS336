"""Optimizer state sharding (ZeRO stage 1; Rajbhandari et al., 2020), A2 section 2.4.

With plain data parallelism every rank stores the full optimizer state; for AdamW that is two
float32 tensors (m and v) per parameter, i.e. twice the size of the model. Here each
parameter is *owned* by exactly one rank, and only the owner keeps optimizer state for it and
updates it. After the local step, every rank broadcasts the parameters it owns, so all ranks
again hold identical, fully updated weights. Optimizer-state memory per rank drops to about
1/world_size of the unsharded amount; the price is one broadcast of the parameters per step.

Gradients must already be averaged across ranks (by any of the DDP wrappers) before step().
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class ShardedOptimizer(torch.optim.Optimizer):
    """Wraps any optimizer class: ShardedOptimizer(model.parameters(), AdamW, lr=1e-3, ...).

    Parameters are assigned to ranks greedily by size (each goes to the rank with the fewest
    elements so far), which balances memory far better than round-robin when tensor sizes
    vary a lot (an embedding matrix vs. a norm gain). The assignment only depends on the order
    and shapes of the parameters, so every rank computes the same one without communicating.
    """

    def __init__(self, params, optimizer_cls: type[torch.optim.Optimizer], **kwargs: Any):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self._optimizer_cls = optimizer_cls
        self._kwargs = kwargs
        self._owner: dict[torch.nn.Parameter, int] = {}
        self._load = [0] * self.world_size
        self.local_optimizer: torch.optim.Optimizer | None = None
        # The base class keeps the *full* parameter list (so zero_grad() clears every grad)
        # and calls add_param_group() below for each group.
        super().__init__(params, defaults=kwargs)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        local = []
        for p in group["params"]:
            owner = min(range(self.world_size), key=lambda r: self._load[r])
            self._owner[p] = owner
            self._load[owner] += p.numel()
            if owner == self.rank:
                local.append(p)
        local_group = {k: v for k, v in group.items() if k != "params"}
        local_group["params"] = local
        if self.local_optimizer is None:
            self.local_optimizer = self._optimizer_cls([local_group], **self._kwargs)
        else:
            self.local_optimizer.add_param_group(local_group)

    @torch.no_grad()
    def step(self, closure=None, **kwargs):
        self._sync_hyperparameters()
        loss = self.local_optimizer.step(closure, **kwargs)
        # Every rank now has correct values only for the parameters it owns; each owner sends
        # its parameters to everyone else: one flattened broadcast per owner rather than one
        # per tensor (world_size collectives per step instead of 111 for the small model).
        for owner in range(self.world_size):
            params = [p for g in self.param_groups for p in g["params"] if self._owner[p] == owner]
            if not params:
                continue
            flat = _flatten_dense_tensors([p.data for p in params])
            dist.broadcast(flat, src=owner)
            if owner != self.rank:
                for p, synced in zip(params, _unflatten_dense_tensors(flat, params)):
                    p.data.copy_(synced)
        return loss

    def _sync_hyperparameters(self) -> None:
        """A training loop changes hyperparameters on the wrapper's param groups (e.g. an LR
        schedule writing group["lr"]); copy them into the local optimizer's groups."""
        for g, lg in zip(self.param_groups, self.local_optimizer.param_groups):
            for k, v in g.items():
                if k != "params":
                    lg[k] = v

    def state_bytes(self) -> int:
        """Bytes of optimizer state held by this rank (for the memory comparison)."""
        return sum(t.numel() * t.element_size() for s in self.local_optimizer.state.values()
                   for t in s.values() if torch.is_tensor(t))
