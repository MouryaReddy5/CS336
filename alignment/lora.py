"""A minimal LoRA (Hu et al., 2021) for the HF Qwen2 model.

Each wrapped linear layer computes

    y = W x + b + (alpha / r) * B (A x)

with the pretrained W, b frozen and only A (r x d_in) and B (d_out x r)
trained. B starts at zero, so the wrapped model is exactly the pretrained
model at step 0.

Why it is here: on this machine full fine-tuning of the 0.5B model needs
~8 GB just for fp32 weights, gradients and AdamW state, and the Mac's 24 GB are
shared with other jobs. With LoRA the frozen base weights can stay in bf16
(1 GB) and only the small adapter has gradients and optimizer state.

``merge_lora_weights`` returns the dense weights W + (alpha/r) B A, which is
what gets copied into the MLX sampler and saved for evaluation.
"""

from __future__ import annotations

import math

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        # Adapter weights are kept in fp32 (they are small) and cast to the
        # activation dtype in forward, so optimizer updates are not lost to
        # bf16 rounding.
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        # Same init as the reference implementation: Kaiming-uniform A, zero B.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return self.base(x) + self.scale * ((x @ a.t()) @ b.t())

    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.float() + self.scale * (self.lora_B @ self.lora_A)
        return w.to(self.base.weight.dtype)


def apply_lora(model: nn.Module, rank: int, alpha: float, targets=DEFAULT_TARGETS) -> list[nn.Parameter]:
    """Freeze ``model`` and wrap every linear layer whose name ends in one of ``targets``.

    Returns the list of trainable (adapter) parameters.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    to_wrap = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[-1] in targets
    ]
    params = []
    for name, module in to_wrap:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        wrapped = LoRALinear(module, rank, alpha).to(module.weight.device)
        setattr(parent, child, wrapped)
        params += [wrapped.lora_A, wrapped.lora_B]
    return params


def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The state dict of the equivalent dense model (HF parameter names, adapters merged in)."""
    out = {}
    lora_modules = {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    for name, tensor in model.state_dict().items():
        if ".lora_A" in name or ".lora_B" in name:
            continue
        if ".base." in name:
            mod_name, pname = name.rsplit(".base.", 1)
            if pname == "weight":
                with torch.no_grad():
                    tensor = lora_modules[mod_name].merged_weight()
            name = f"{mod_name}.{pname}"
        out[name] = tensor
    return out


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter weights (small; used for checkpoints and resuming)."""
    return {k: v for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}
