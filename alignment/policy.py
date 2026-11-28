"""Loading the trainable policy, saving checkpoints, and small training utilities."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from alignment.lora import apply_lora, lora_state_dict, merged_state_dict


def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_policy(path: str, lora_rank: int, lora_alpha: float, device: torch.device,
                gradient_checkpointing: bool = False):
    """Load a bf16 base model from ``path`` and attach fresh LoRA adapters.

    Returns (model, tokenizer, trainable_params). The base weights are bf16
    and frozen; the adapters are fp32 (see alignment/lora.py).
    """
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    params = apply_lora(model, lora_rank, lora_alpha)
    model.to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False  # no KV cache during training forward passes
    return model, tok, params


def save_merged(model, tokenizer, out_dir: Path) -> None:
    """Save the adapter-merged dense model in HF format (loadable by HF and MLX)."""
    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in merged_state_dict(model).items()}
    if model.config.tie_word_embeddings:
        sd.pop("lm_head.weight", None)  # same tensor as embed_tokens; safetensors refuses shared storage
    save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    # Write to a temporary directory and rename, so an interrupted save never
    # leaves a half-written checkpoint behind.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def save_training_state(path: Path, model, optimizer, step: int, extra: dict | None = None) -> None:
    state = {
        "lora": {k: v.detach().cpu() for k, v in lora_state_dict(model).items()},
        "optimizer": optimizer.state_dict(),
        "step": step,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
        "extra": extra or {},
    }
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic on POSIX


def load_training_state(path: Path, model, optimizer) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["lora"], strict=False)
    assert not unexpected, unexpected
    assert all(".lora_" not in k for k in missing), "adapter weights missing from checkpoint"
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    return state


def cosine_lr(step: int, max_lr: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    """Linear warmup to ``max_lr``, then cosine decay to ``min_ratio * max_lr`` at ``total``."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


class JsonlLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def limit_memory(torch_gb: float = 8.0, mlx_gb: float = 3.0) -> None:
    """Cap this process's GPU memory so the shared 24 GB Mac stays usable.

    PyTorch then raises an out-of-memory error instead of growing until the
    system swaps (which made training ~5x slower in a first test). MLX's limit
    is soft: it frees its buffer cache and waits rather than failing.
    """
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(torch_gb * 1e9 / torch.mps.recommended_max_memory())
    try:
        import mlx.core as mx

        mx.set_memory_limit(int(mlx_gb * 1e9))
        mx.set_cache_limit(int(0.5e9))
    except ImportError:
        pass
