"""All-reduce latency with the gloo backend on CPU (A2 section 2.1.3).

Float32 tensors of 1 MB, 10 MB, 100 MB and 1 GB, world sizes 2, 4 and 6, all processes on this
one machine. Each rank times its own calls (with a barrier before each so all ranks start
together); the reported time for a call is the slowest rank's, since an all-reduce is only
done when every rank has the result.

Usage: python scripts/systems_benchmark_allreduce.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from systems.benchmark import environment, save_json  # noqa: E402
from systems.dist_utils import launch  # noqa: E402

SIZES_MB = [1, 10, 100, 1000]
WORLD_SIZES = [2, 4, 6]


def _worker(rank: int, world_size: int, sizes_mb: list[int], warmup: int, steps: int):
    out = {}
    for mb in sizes_mb:
        t = torch.ones(mb * 1_000_000 // 4, dtype=torch.float32)
        times = []
        for i in range(warmup + steps):
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(t)
            dt = time.perf_counter() - t0
            if i >= warmup:
                times.append(dt)
        out[mb] = times
    return out


def main():
    rows = []
    for ws in WORLD_SIZES:
        per_rank = launch(_worker, ws, SIZES_MB, 3, 10, threads_per_rank=1)
        for mb in SIZES_MB:
            # slowest rank per call, then statistics over calls
            per_call = [max(r[mb][i] for r in per_rank) for i in range(len(per_rank[0][mb]))]
            mean = statistics.fmean(per_call)
            # Bus bandwidth as NCCL defines it: a ring all-reduce moves 2 (n-1)/n of the data
            # through each rank, so this is comparable across world sizes.
            busbw = 2 * (ws - 1) / ws * mb * 1e6 / mean / 1e9
            rows.append(dict(world_size=ws, size_mb=mb, mean_ms=1e3 * mean,
                             std_ms=1e3 * statistics.stdev(per_call), bus_bandwidth_gbps=busbw))
            print(f"world {ws}  {mb:5d} MB  {1e3 * mean:9.2f} ms  ± {1e3 * statistics.stdev(per_call):7.2f}"
                  f"   bus bw {busbw:6.2f} GB/s", flush=True)
    env = environment()
    print("wrote", save_json("allreduce.json", {"environment": env, "results": rows}))


if __name__ == "__main__":
    main()
