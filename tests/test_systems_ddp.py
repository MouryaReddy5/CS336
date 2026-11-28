"""Data-parallel training and optimizer-state sharding vs. single-process training.

Each rank starts from a *different* random initialization, so these tests also check that the
wrappers broadcast rank 0's parameters. After several AdamW steps on its shard of the batch,
every rank must hold the same parameters as one process trained on the full batch from rank
0's initialization.
"""
import pytest
import torch
import torch.distributed as dist

from minilm.model import TransformerLM
from minilm.training import AdamW, cross_entropy
from systems.ddp import (DDPBucketed, DDPIndividualParameters, allreduce_gradients_flat,
                         allreduce_gradients_naive, broadcast_module)
from systems.dist_utils import launch
from systems.sharded_optimizer import ShardedOptimizer

CFG = dict(vocab_size=64, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64)
BATCH, STEPS, LR = 8, 5, 3e-3
VARIANTS = ["naive", "flat", "individual", "bucketed_tiny", "bucketed_small", "bucketed_one",
            "sharded", "sharded_overlap"]


def _data():
    g = torch.Generator().manual_seed(123)
    x = torch.randint(0, CFG["vocab_size"], (STEPS, BATCH, CFG["context_length"]), generator=g)
    return x, torch.roll(x, -1, dims=-1)


def _model(seed):
    torch.manual_seed(seed)
    return TransformerLM(**CFG)


def _train(model, wrapped, opt, sync, xs, ys):
    for x, y in zip(xs, ys):
        opt.zero_grad(set_to_none=True)
        loss = cross_entropy(wrapped(x), y)
        loss.backward()
        sync()
        opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _worker(rank, world_size):
    xs, ys = _data()
    n = BATCH // world_size
    xs, ys = xs[:, rank * n:(rank + 1) * n], ys[:, rank * n:(rank + 1) * n]
    out = {}
    for variant in VARIANTS:
        model = _model(seed=rank)  # deliberately different on every rank
        wrapped, sync = model, lambda: None
        if variant in ("naive", "flat", "sharded"):
            broadcast_module(model)
            fn = allreduce_gradients_naive if variant == "naive" else allreduce_gradients_flat
            sync = lambda fn=fn, m=model: fn(m)
        elif variant in ("individual", "sharded_overlap"):
            wrapped = DDPIndividualParameters(model)
            sync = wrapped.finish_gradient_synchronization
        else:
            mb = {"bucketed_tiny": 1e-4, "bucketed_small": 0.02, "bucketed_one": 1000}[variant]
            wrapped = DDPBucketed(model, mb)
            sync = wrapped.finish_gradient_synchronization
            out[variant + "_n_buckets"] = len(wrapped.buckets)
        if variant.startswith("sharded"):
            opt = ShardedOptimizer(model.parameters(), AdamW, lr=LR, weight_decay=0.1)
        else:
            opt = AdamW(model.parameters(), lr=LR, weight_decay=0.1)
        out[variant] = _train(model, wrapped, opt, sync, xs, ys)
        if variant == "sharded":
            out["sharded_state_bytes"] = opt.state_bytes()
    return out


@pytest.fixture(scope="module")
def reference():
    xs, ys = _data()
    model = _model(seed=0)
    opt = AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    params = _train(model, model, opt, lambda: None, xs, ys)
    state_bytes = sum(t.numel() * t.element_size() for s in opt.state.values() for t in s.values()
                      if torch.is_tensor(t))
    return params, state_bytes


@pytest.fixture(scope="module", params=[2, 4])
def distributed(request):
    return request.param, launch(_worker, request.param, threads_per_rank=1)


@pytest.mark.parametrize("variant", VARIANTS)
def test_matches_single_process(distributed, reference, variant):
    world_size, results = distributed
    ref, _ = reference
    for rank, res in enumerate(results):
        for name, p in res[variant].items():
            assert torch.allclose(p, ref[name], atol=1e-5, rtol=1e-4), (world_size, rank, name)
    # sanity: training actually moved the parameters away from the initialization
    init = _model(seed=0).state_dict()
    assert any(not torch.allclose(ref[k], init[k]) for k in ref)


def test_bucket_counts(distributed):
    _, results = distributed
    n_params = len(list(_model(0).parameters()))
    assert results[0]["bucketed_tiny_n_buckets"] == n_params   # every tensor exceeds 100 bytes
    assert 1 < results[0]["bucketed_small_n_buckets"] < n_params
    assert results[0]["bucketed_one_n_buckets"] == 1


def test_sharded_state_is_partitioned(distributed, reference):
    """The ranks' optimizer states add up to exactly the unsharded state, and each rank holds
    only part of it."""
    world_size, results = distributed
    _, full = reference
    per_rank = [r["sharded_state_bytes"] for r in results]
    # AdamW here stores m, v and an integer step count per parameter; the count is a Python
    # int, so only m and v are counted.
    assert sum(per_rank) == full
    assert max(per_rank) < full
    assert max(per_rank) <= 1.5 * full / world_size  # greedy balancing keeps shards close


def _unused_param_worker(rank, world_size):
    """A parameter that gets no gradient must not deadlock the bucketed wrapper."""
    torch.manual_seed(0)
    model = torch.nn.ModuleDict({"used": torch.nn.Linear(4, 4), "unused": torch.nn.Linear(4, 4)})
    ddp = DDPBucketed(model, bucket_size_mb=1000)
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        ddp.module["used"](torch.full((2, 4), float(rank + 1))).sum().backward()
        ddp.finish_gradient_synchronization()
    return model["used"].weight.grad.clone(), model["unused"].weight.grad.clone()


def test_bucketed_with_unused_parameter():
    results = launch(_unused_param_worker, 2, threads_per_rank=1)
    (g0, u0), (g1, u1) = results
    assert torch.equal(g0, g1)
    assert torch.allclose(g0, torch.full((4, 4), 2 * 1.5))  # mean of rank inputs 1 and 2, x 2 rows
    assert torch.equal(u0, torch.zeros(4, 4))


def _allreduce_worker(rank, world_size):
    t = torch.full((10,), float(rank))
    dist.all_reduce(t)
    return t


def test_gloo_allreduce_smoke():
    out = launch(_allreduce_worker, 3, threads_per_rank=1)
    for t in out:
        assert torch.equal(t, torch.full((10,), 3.0))  # 0 + 1 + 2
