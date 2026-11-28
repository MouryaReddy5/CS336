"""Data-parallel training benchmark on CPU with gloo (A2 sections 2.2 - 2.4).

The model is the A1 TransformerLM at the handout's "small" size (12 layers, d_model 768,
~129M parameters with the 10k vocabulary), float32 on CPU. Each rank processes its own
`--batch` sequences of `--context` tokens per step. For each variant every step is split into

  compute   forward + backward. For the overlapping wrappers this includes launching the
            asynchronous all-reduces from the gradient hooks.
  sync      the blocking part of gradient synchronization: the all-reduce calls for the naive
            and flat versions, finish_gradient_synchronization() (waiting for the in-flight
            all-reduces) for the overlapping ones. This is the communication time that is
            *not* hidden behind computation.
  optimizer AdamW step (for the sharded optimizer: the local step plus the broadcasts).

"no_comm" skips gradient synchronization entirely (ranks drift apart; it is not a correct
training method) to measure compute alone under the same CPU sharing.

Memory: the sharded run reports per-rank bytes of parameters, gradients and optimizer state
(counted from the tensors) and the process's peak resident set size.

Usage: python scripts/systems_benchmark_ddp.py [--world-size 2] [--steps 10]
"""

from __future__ import annotations

import argparse
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from minilm.model import TransformerLM  # noqa: E402
from minilm.training import AdamW, cross_entropy  # noqa: E402
from systems.benchmark import MODEL_SIZES, VOCAB_SIZE, environment, save_json  # noqa: E402
from systems.ddp import (DDPBucketed, DDPIndividualParameters, allreduce_gradients_flat,  # noqa: E402
                         allreduce_gradients_naive, broadcast_module)
from systems.dist_utils import launch  # noqa: E402
from systems.sharded_optimizer import ShardedOptimizer  # noqa: E402

VARIANTS = ["no_comm", "naive", "flat", "individual", "bucketed_1", "bucketed_10", "bucketed_100",
            "bucketed_1000", "individual+sharded"]


def _bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS


def _worker(rank, world_size, variant, size, context, batch, warmup, steps):
    torch.manual_seed(rank)
    model = TransformerLM(VOCAB_SIZE, context, **MODEL_SIZES[size])
    wrapped, sync = model, lambda: None
    if variant in ("naive", "flat"):
        broadcast_module(model)
        fn = allreduce_gradients_naive if variant == "naive" else allreduce_gradients_flat
        sync = lambda: fn(model)
    elif variant.startswith("individual"):
        wrapped = DDPIndividualParameters(model)
        sync = wrapped.finish_gradient_synchronization
    elif variant.startswith("bucketed"):
        wrapped = DDPBucketed(model, float(variant.split("_")[1]))
        sync = wrapped.finish_gradient_synchronization
    if variant.endswith("sharded"):
        opt = ShardedOptimizer(model.parameters(), AdamW, lr=1e-4)
    else:
        opt = AdamW(model.parameters(), lr=1e-4)
    rss_init = _rss_gib()

    g = torch.Generator().manual_seed(1000 + rank)
    rows = []
    for i in range(warmup + steps):
        x = torch.randint(0, VOCAB_SIZE, (batch, context), generator=g)
        y = torch.randint(0, VOCAB_SIZE, (batch, context), generator=g)
        t0 = time.perf_counter()
        loss = cross_entropy(wrapped(x), y)
        loss.backward()
        t1 = time.perf_counter()
        sync()
        t2 = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        t3 = time.perf_counter()
        if i >= warmup:
            rows.append(dict(compute=t1 - t0, sync=t2 - t1, optimizer=t3 - t2, total=t3 - t0))

    state = opt.local_optimizer.state if isinstance(opt, ShardedOptimizer) else opt.state
    mem = dict(
        params_gib=_bytes(model.parameters()) / 2**30,
        grads_gib=_bytes(model.parameters()) / 2**30,  # one fp32 grad per parameter during the step
        optimizer_state_gib=_bytes(t for s in state.values() for t in s.values() if torch.is_tensor(t)) / 2**30,
        peak_rss_gib=_rss_gib(), rss_after_init_gib=rss_init,
    )
    checksum = sum(p.double().sum().item() for p in model.parameters())
    return dict(rows=rows, memory=mem, checksum=checksum)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--size", default="small")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batch", type=int, default=2, help="sequences per rank per step")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()

    env = environment()
    out = []
    for variant in args.variants.split(","):
        per_rank = launch(_worker, args.world_size, variant, args.size, args.context, args.batch,
                          args.warmup, args.steps)
        # A step is as slow as its slowest rank, so take the max over ranks per step.
        steps = [{k: max(r["rows"][i][k] for r in per_rank) for k in per_rank[0]["rows"][i]}
                 for i in range(args.steps)]
        summary = {k: dict(mean_ms=1e3 * statistics.fmean(s[k] for s in steps),
                           std_ms=1e3 * statistics.stdev(s[k] for s in steps)) for k in steps[0]}
        consistent = len({round(r["checksum"], 3) for r in per_rank}) == 1
        row = dict(variant=variant, world_size=args.world_size, summary=summary,
                   memory=[r["memory"] for r in per_rank], ranks_identical=consistent)
        out.append(row)
        print(f"{variant:20s} total {summary['total']['mean_ms']:8.1f} ± {summary['total']['std_ms']:6.1f} ms"
              f" | compute {summary['compute']['mean_ms']:8.1f} | sync {summary['sync']['mean_ms']:8.1f}"
              f" | opt {summary['optimizer']['mean_ms']:7.1f} | identical {consistent}"
              f" | opt state/rank {per_rank[0]['memory']['optimizer_state_gib']:.3f} GiB"
              f" | peak rss {max(r['memory']['peak_rss_gib'] for r in per_rank):.2f} GiB", flush=True)
    env["other_jobs_at_end"] = environment()["other_jobs_at_start"]
    cfg = {k: getattr(args, k) for k in ("world_size", "size", "context", "batch", "warmup", "steps")}
    print("wrote", save_json(f"ddp_ws{args.world_size}.json", {"environment": env, "config": cfg, "results": out}))


if __name__ == "__main__":
    main()
