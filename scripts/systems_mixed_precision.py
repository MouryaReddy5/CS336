"""Mixed-precision experiments from A2 section 1.1.5.

1. Accumulation: add 0.01 one thousand times (exact answer 10) with the accumulator and the
   addend in different precisions, the handout's four variants plus bf16 versions.
2. Autocast dtypes: which dtype each intermediate of the handout's ToyModel has under
   torch.autocast on MPS, for float16 and bfloat16.

Usage: python scripts/systems_mixed_precision.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from systems.benchmark import environment, save_json  # noqa: E402

F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16


def accumulate(acc_dtype, add_dtype, upcast_addend=False) -> float:
    s = torch.tensor(0, dtype=acc_dtype)
    for _ in range(1000):
        x = torch.tensor(0.01, dtype=add_dtype)
        s += x.to(acc_dtype) if upcast_addend else x  # in-place add casts x to s's dtype anyway
    return s.item()


class ToyModel(nn.Module):
    """The handout's model: Linear -> ReLU -> LayerNorm -> Linear."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()
        self.seen = {}

    def forward(self, x):
        x = self.relu(self.fc1(x))
        self.seen["fc1 output"] = x.dtype
        x = self.ln(x)
        self.seen["layernorm output"] = x.dtype
        x = self.fc2(x)
        self.seen["logits"] = x.dtype
        return x


def autocast_dtypes(dtype, device="mps") -> dict[str, str]:
    torch.manual_seed(0)
    model = ToyModel(8, 4).to(device)
    x = torch.randn(16, 8, device=device)
    y = torch.randint(0, 4, (16,), device=device)
    with torch.autocast(device, dtype=dtype):
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
    loss.backward()
    out = {"parameters": str(model.fc1.weight.dtype)}
    out.update({k: str(v) for k, v in model.seen.items()})
    out["loss"] = str(loss.dtype)
    out["gradients"] = str(model.fc1.weight.grad.dtype)
    return out


def main():
    cases = [
        ("fp32 accumulator, fp32 addend", F32, F32, False),
        ("fp16 accumulator, fp16 addend", F16, F16, False),
        ("fp32 accumulator, fp16 addend", F32, F16, False),
        ("fp32 accumulator, fp16 addend upcast explicitly", F32, F16, True),
        ("bf16 accumulator, bf16 addend", BF16, BF16, False),
        ("fp32 accumulator, bf16 addend", F32, BF16, False),
    ]
    acc = []
    for name, a, b, up in cases:
        v = accumulate(a, b, up)
        # what 0.01 actually is after rounding to the addend's dtype, times 1000
        ideal = 1000 * torch.tensor(0.01, dtype=b).double().item()
        acc.append({"case": name, "result": v, "error": v - 10.0, "1000 x rounded addend": ideal})
        print(f"{name:52s} {v:.6f}   (1000 x rounded 0.01 = {ideal:.6f})")

    dtypes = {}
    if torch.backends.mps.is_available():
        for d in (F16, BF16):
            dtypes[str(d)] = autocast_dtypes(d)
            print(d, dtypes[str(d)])
    path = save_json("mixed_precision.json", {"environment": environment(), "accumulation": acc,
                                              "autocast_dtypes": dtypes})
    print("wrote", path)


if __name__ == "__main__":
    main()
