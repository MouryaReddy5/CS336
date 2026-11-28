"""Helpers to run a function on several local processes with a gloo process group."""

from __future__ import annotations

import os
import socket
import traceback
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank: int, world_size: int, port: int, threads: int, fn: Callable, args: tuple, queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    # Bind gloo to the loopback interface (macOS: lo0); otherwise it tries to resolve the
    # hostname, warns, and falls back to loopback anyway.
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    # Split the CPU cores between ranks; otherwise every process starts one intra-op thread
    # per core and they all fight over the same cores.
    torch.set_num_threads(threads)
    try:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        result = fn(rank, world_size, *args)
        dist.barrier()
        queue.put((rank, "ok", result))
    except Exception:
        queue.put((rank, "error", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def launch(fn: Callable[..., Any], world_size: int, *args, threads_per_rank: int | None = None,
           timeout: float = 900.0) -> list[Any]:
    """Run fn(rank, world_size, *args) on `world_size` spawned processes and return the
    per-rank results (in rank order). `fn` must be importable (defined at module top level)."""
    if threads_per_rank is None:
        threads_per_rank = max(1, (os.cpu_count() or 1) // world_size)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=_entry, args=(r, world_size, port, threads_per_rank, fn, args, queue))
             for r in range(world_size)]
    for p in procs:
        p.start()
    results: dict[int, Any] = {}
    errors = []
    for _ in procs:
        try:
            rank, status, payload = queue.get(timeout=timeout)
        except Exception:  # queue.Empty: a rank died without reporting (e.g. killed)
            errors.append(f"timed out after {timeout:.0f} s waiting for a rank")
            break
        if status == "ok":
            results[rank] = payload
        else:
            errors.append(f"rank {rank}:\n{payload}")
            break  # the other ranks may be stuck in a collective; don't wait for them
    if errors:
        for p in procs:
            p.terminate()
        raise RuntimeError("\n".join(errors))
    for p in procs:
        p.join()
    return [results[r] for r in range(world_size)]
