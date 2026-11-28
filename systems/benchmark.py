"""Timing and memory helpers shared by the scripts/systems_*.py benchmarks.

GPU work on MPS is asynchronous: a Python call returns as soon as the kernels are queued.
A timer around a call therefore measures queuing, not execution, unless the queue is drained
first and after. `timed()` calls torch.mps.synchronize() on both sides of every measured step.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Callable

import torch

# Model sizes from the assignment handout (Table 1). Vocabulary 10,000 and batch size 4 are
# the handout's defaults too.
MODEL_SIZES: dict[str, dict[str, int]] = {
    "small":  dict(d_model=768,  d_ff=3072,  num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096,  num_layers=24, num_heads=16),
    "large":  dict(d_model=1280, d_ff=5120,  num_layers=36, num_heads=20),
    "xl":     dict(d_model=1600, d_ff=6400,  num_layers=48, num_heads=25),
    "2.7B":   dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
}
VOCAB_SIZE = 10_000

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def synchronize(device: str | torch.device) -> None:
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn: Callable[[], object], device, warmup: int, steps: int) -> list[float]:
    """Run fn `warmup` times untimed, then `steps` times, returning each step's wall time in
    seconds with the device queue drained before and after."""
    for _ in range(warmup):
        fn()
    synchronize(device)
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        fn()
        synchronize(device)
        times.append(time.perf_counter() - t0)
    return times


def summarize(times: list[float]) -> dict[str, float]:
    return {
        "mean_ms": 1e3 * statistics.fmean(times),
        "std_ms": 1e3 * (statistics.stdev(times) if len(times) > 1 else 0.0),
        "min_ms": 1e3 * min(times),
        "n": len(times),
    }


def mps_memory() -> dict[str, float]:
    """Live tensor memory and the allocator's total pool, in GiB. MPS has no peak counter
    (there is no torch.mps.max_memory_allocated), so the pool size, which only grows until
    empty_cache(), is used as an upper bound on the peak."""
    return {
        "allocated_gib": torch.mps.current_allocated_memory() / 2**30,
        "driver_gib": torch.mps.driver_allocated_memory() / 2**30,
    }


def other_gpu_jobs() -> list[str]:
    """Command lines of other Python training/benchmark processes on this machine, so results
    can record whether the GPU was shared while they were measured."""
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    me = os.getpid()
    jobs = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) in (me, os.getppid()):
            continue
        if cmd.startswith(("/bin/zsh", "/bin/bash", "zsh", "bash")):
            continue  # shell wrappers, including the one running this benchmark
        if "python" in cmd and any(w in cmd for w in ("scaling", "alignment", "train", "bench", "data_pipeline")):
            if "systems_" not in cmd:  # our own benchmark subprocesses
                jobs.append(cmd[:160])
    return jobs


def environment() -> dict[str, object]:
    return {
        "torch": torch.__version__,
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "mps_high_watermark_ratio": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "default"),
        "other_jobs_at_start": other_gpu_jobs(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def save_json(name: str, payload: object) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2))
    return path


def is_oom(e: BaseException) -> bool:
    msg = str(e).lower()
    return "out of memory" in msg or "invalid buffer size" in msg or "mpsndarray" in msg
