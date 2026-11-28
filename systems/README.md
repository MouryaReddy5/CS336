# Assignment 2: Systems, on a MacBook

This is my implementation of Stanford CS336 (Spring 2025) Assignment 2. The assignment makes the Assignment 1 Transformer (`minilm/`) faster and trains it across several processes.

The course runs on NVIDIA H100s with Triton, CUDA and NCCL. I adapted it to an **Apple M5 MacBook (10 CPU cores: 4 performance + 6 efficiency, 24 GB unified memory)** using PyTorch 2.15's MPS (Metal) backend. There is no NVIDIA GPU here, so there is no CUDA, Triton or NCCL. These are the substitutions:

| Course (H100) | Here (Apple M5) |
|---|---|
| `torch.cuda.synchronize()` around timers | `torch.mps.synchronize()` |
| Nsight Systems kernel timeline | Not available. I time each piece of the model on its own with a synchronize before and after (section 1.4) |
| `torch.cuda.max_memory_allocated()` | MPS has no peak counter. I use live tensor bytes (`torch.mps.current_allocated_memory()`) and the allocator pool (`driver_allocated_memory()`), which bounds the peak from above |
| FlashAttention-2 in Triton | FlashAttention-2 as Metal compute kernels, compiled at runtime by `torch.mps.compile_shader` |
| NCCL across GPUs | `gloo` across CPU processes on one machine |

## Read this first: how the numbers were measured

- **On an idle machine.** Every number below was measured on this laptop by a script in this repository, with no other jobs from this project running. Each result file in `systems/results/` records the other heavy jobs found at the start and end of the run; for these results that list is empty.
  - An earlier set of measurements, taken while scaling-law and SFT/GRPO training shared the GPU and CPU, came out 1.5 to 4 times slower, with much larger spread. I replaced it with this idle run. One 4-process DDP run from that period is kept as `systems/results/loaded_rerun_ddp_ws4.json` to show how sensitive these numbers are to other load.
- **Small times are noisy.** Times below about 1 ms are dominated by launch overhead. Some backward times for tiny inputs come out negative: backward is computed as (forward+backward) − forward, so a negative value is noise in the difference between two means. Ignore N ≤ 1024 in the attention tables.
- **GPU memory was capped at 10.66 GiB.** The benchmarks set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6`, so a configuration that needs more fails with an out-of-memory error instead of pushing the machine into swap. I kept the cap for the idle run so that the "what fits" results stay comparable.
  - **"OOM" in the tables means "does not fit in 10.66 GiB", not "does not fit in 24 GB".** With the default ratio of 1.0 (about 17.8 GiB), somewhat more would fit.
- **The DDP benchmarks are CPU-only**: several processes on the same 10 cores, talking over loopback.

The tables are generated from the JSON files by `scripts/systems_report.py`, which writes `systems/results/tables.md` and the plots in `docs/systems_*.png`.

## What is where

| Assignment section | What I built | Files |
|---|---|---|
| 1.1 Benchmarking and profiling | End-to-end timing (forward, backward, AdamW step), warm-up, fp32 vs bf16 autocast, memory vs context length, a per-piece time breakdown, the mixed-precision accumulation experiment | `systems/benchmark.py`, `scripts/systems_benchmark_model.py`, `scripts/systems_profile.py`, `scripts/systems_mixed_precision.py` |
| 1.2 Attention benchmarking | Naive attention time and memory vs sequence length and head dim; `torch.compile` version | `systems/attention.py`, `scripts/systems_benchmark_attention.py naive` |
| 1.3 FlashAttention-2 (a) | Tiled forward and backward in pure PyTorch as a `torch.autograd.Function` | `systems/flash_attention.py` |
| 1.3 FlashAttention-2 (b) | The same algorithm as three Metal GPU kernels (forward, dK/dV, dQ), benchmarked against naive, `torch.compile` and `F.scaled_dot_product_attention` | `systems/flash_metal.py`, `scripts/systems_benchmark_attention.py flash` |
| 2.1 Communication | gloo all-reduce latency vs tensor size and number of processes | `scripts/systems_benchmark_allreduce.py` |
| 2.2-2.3 DDP | Naive per-parameter all-reduce, one flattened all-reduce, overlapped per-parameter all-reduce (gradient hooks), overlapped bucketed all-reduce | `systems/ddp.py`, `systems/dist_utils.py`, `scripts/systems_benchmark_ddp.py` |
| 2.4 Optimizer state sharding | ZeRO stage 1 wrapper around any optimizer | `systems/sharded_optimizer.py` |

Tests: `tests/test_systems_flash.py` (57 tests) and `tests/test_systems_ddp.py` (22 tests); see [Tests](#tests).

---

## 1. Single-device performance

### 1.1 End-to-end timing of the Assignment 1 model

The course's five model sizes (vocabulary 10,000), batch 4, context 512, random tokens. Three warm-up steps, then 10 timed steps, with a synchronize after each phase. Each configuration runs in its own process. If a full training step does not fit, the script tries forward+backward without an optimizer, then a forward pass under `torch.no_grad()`.

| size | parameters | what fit (10.66 GiB cap) | fp32 forward | fp32 backward | fp32 AdamW | bf16 forward | bf16 backward | bf16 AdamW |
|---|---|---|---|---|---|---|---|---|
| small | 129M | full training step | 297 ± 1 | 644 ± 1 | 76 ± 0.3 | 194 ± 1 | 400 ± 2 | 76 ± 0.4 |
| medium | 423M | fp32: inference only; bf16: forward+backward | 891 ± 11 (no_grad) | | | 524 ± 10 | 1083 ± 9 | |
| large | 969M | inference only | 1867 ± 2 (no_grad) | | | 1065 ± 11 (no_grad) | | |
| xl | 2.0B | inference only | 3712 ± 65 (no_grad) | | | 1830 ± 2 (no_grad) | | |
| 2.7B | 3.4B | nothing (the fp32 weights alone are 13.6 GB) | | | | | | |

All times are milliseconds, mean ± standard deviation over 10 steps.

- **Backward takes about twice as long as forward** (644 vs 297 ms for small in fp32). That matches the FLOP count: backward computes two matrix products per forward matrix product, one for the input gradient and one for the weight gradient.
- **bf16 autocast makes the small model's step 1.52x faster** (1016 → 670 ms), and roughly halves forward time for the larger models' inference (2.0x for xl). The weights, the AdamW state and the AdamW step stay in fp32, so the optimizer time does not change (76 ms either way). Autocast only speeds up the matmuls. The softmax, RMSNorm and cross-entropy in `minilm/` explicitly upcast to fp32, and on this GPU those memory-bound ops are a large share of the time (section 1.4).
- **Throughput.** A training step of the small model is about 6 × 129M × 2048 tokens ≈ 1.6 TFLOP, plus attention. At 1.02 s that is roughly 1.6 TFLOP/s in fp32 end to end.
- **What fits.** A full fp32 AdamW step needs 16 bytes per parameter before any activations: 4 for the weight, 4 for the gradient, 8 for the two Adam moments. For medium that is 6.8 GB, and the naive attention activations at context 512 push it past the cap.

### 1.2 Warm-up

Per-step time of the small model with no warm-up at all, in ms (`model_warmup.json`):

| dtype | step 1 | step 2 | step 3 | step 4 | step 5 | steps 6-15 |
|---|---|---|---|---|---|---|
| fp32 | 1204 | 1034 | 1045 | 1016 | 1017 | 1014-1049 |
| bf16 | 1076 | 679 | 670 | 668 | 670 | 669-675 |

- **The first step is the slow one.** It is 17% slower in fp32 and 60% slower in bf16. On the first call MPS builds a Metal compute pipeline for every kernel and shape it has not seen before, and the caching allocator has to request every buffer from the driver.
- **bf16 pays more on the first step** because it adds the cast kernels and the bf16 matmul variants to that compilation.
- **After step 2 the times are flat.** Without warm-up, a mean over a few steps would be biased upward by the first step. That is why every benchmark here discards its first steps.

### 1.3 Memory vs context length

Small model, batch 4, in GiB (`model_memory.json`). "Live after forward" is the memory of all tensors alive after the forward pass of a training step: the weights plus every activation autograd saved for backward. "Pool after step" is the allocator's total, which bounds the training step's peak from above.

| context | fp32: inference pool | fp32: train live after forward | fp32: train pool after step | bf16: train live after forward | bf16: train pool after step |
|---|---|---|---|---|---|
| 128 | 1.01 | 1.16 | 3.20 | 1.15 | 3.22 |
| 256 | 1.01 | 2.05 | 4.01 | 1.74 | 4.32 |
| 512 | 1.01 | 4.46 | 7.03 | 3.32 | 6.33 |
| 1024 | 2.01 | OOM | OOM | 8.18 | 10.32 |

- **Inference needs almost nothing beyond the 0.48 GiB of weights.** Under `no_grad`, each layer's activations are freed as soon as the next layer has used them.
- **Training keeps every layer's activations.** Subtracting the weights, the fp32 activations are 0.68, 1.57 and 3.98 GiB at contexts 128, 256 and 512. Each doubling of the context multiplies them by 2.3x and then 2.5x, which is more than 2x. Most activations grow linearly with context, but naive attention saves several N × N score matrices per layer, and those grow quadratically. At context 1024 the quadratic part dominates. That is the memory problem FlashAttention removes (section 1.6).
- **bf16 saves activation memory** (3.32 vs 4.46 GiB at 512), because the matmul outputs saved for backward are half the size. It does not save weight or optimizer memory.

### 1.4 Where the time goes (profiling)

The course uses Nsight Systems. On a Mac, `torch.profiler` offers no MPS activity, and its CPU activity only records the time Python spends *queuing* Metal work. In the run in `profile_forward.json` it recorded 11 ms of CPU time for a forward+backward of the small model that took 2.5 s of wall time under the profiler (0.94 s without it, section 1.1). So the profiler cannot attribute GPU time.

Instead, `scripts/systems_profile.py` runs each piece of one Transformer block of the small model (batch 4, context 512, fp32) on its own, 30 times, with a synchronize before and after, and counts matmul FLOPs by hand:

| piece | ms | GFLOP | achieved TFLOP/s |
|---|---|---|---|
| RMSNorm | 0.78 | - | |
| Q, K, V projections | 2.22 | 7.25 | 3.26 |
| RoPE on q and k | 1.45 | - | |
| attention scores QKᵀ | 0.83 | 1.61 | 1.95 |
| causal mask + softmax | 6.38 | - | |
| probabilities × V | 0.76 | 1.61 | 2.13 |
| output projection | 0.88 | 2.42 | 2.74 |
| SwiGLU feed-forward | 9.95 | 28.99 | 2.91 |
| LM head (once per model) | 8.76 | 31.46 | 3.59 |
| cross-entropy (once per model) | 5.21 | - | |

- **The softmax is the most expensive part of attention, while doing almost none of its FLOPs.** It takes 6.4 ms against 0.8 + 0.8 ms for the two attention matmuls, which do 3.2 GFLOP between them. The softmax does almost no arithmetic but reads and writes the full B × h × N × N score tensor several times: mask, max, subtract, exp, sum, divide. That makes it memory-bandwidth bound.
- **RoPE and RMSNorm together cost as much as the QKV projections** (2.2 ms each), for the same reason: they are elementwise ops implemented as several separate PyTorch kernels.
- **Fusing these memory-bound chains into one kernel is exactly what FlashAttention does for attention**, and what `torch.compile` does generically.
- **The large matmuls reach 2.7-3.6 TFLOP/s in fp32** (projections, FFN, LM head). The smaller attention matmuls reach about 2.

### 1.5 Mixed precision

**Accumulation experiment.** Add 0.01 one thousand times; the exact answer is 10 (`mixed_precision.json`):

| accumulator | addend | result | 1000 × (0.01 rounded to the addend's dtype) |
|---|---|---|---|
| fp32 | fp32 | 10.000134 | 10.000000 |
| fp16 | fp16 | 9.953125 | 10.002136 |
| fp32 | fp16 | 10.002136 | 10.002136 |
| fp32 | fp16, cast to fp32 first | 10.002136 | 10.002136 |
| bf16 | bf16 | **4.000000** | 10.009766 |
| fp32 | bf16 | 10.009766 | 10.009766 |

There are two separate errors here:

1. **Representation error.** 0.01 has no exact binary form. In fp16 it rounds to 0.010002136, in bf16 to 0.010009766. With an fp32 accumulator, the sum is exactly 1000 times that rounded addend, so the error comes only from the addend's precision, not from the summation.
2. **Accumulation error.** This is the dangerous one. As the running sum grows, the gap between adjacent representable numbers grows too, and each small addend is rounded to that gap.
   - An fp16 sum near 8 has a gap of 2⁻⁷ ≈ 0.0078, so each +0.01 is rounded and the result drifts to 9.95.
   - bf16 has only 8 bits of significand. Once the sum reaches 4, the gap is 2⁻⁵ = 0.03125. Adding 0.01, less than half a gap, rounds back to the same number, so **the sum stops growing at 4**.
   - Even the fp32 sum is off by 1.3e-4.

This is why mixed-precision training keeps accumulators in fp32: matmul accumulators, reductions in softmax and norms, the loss, and the optimizer's moments and master weights.

**What autocast does on MPS.** The handout's ToyModel is Linear → ReLU → LayerNorm → Linear. The dtypes are the same for fp16 and bf16:

| tensor | dtype under `torch.autocast("mps", dtype=...)` |
|---|---|
| parameters | float32 (autocast never changes the stored weights) |
| output of the first Linear | float16 / bfloat16 |
| LayerNorm output | float32 (LayerNorm is on autocast's "run in fp32" list) |
| logits | float16 / bfloat16 |
| loss | float32 |
| gradients | float32 (they match the parameters' dtype) |

### 1.6 Naive attention: time and memory

Batch 8, one head, non-causal, fp32. Memory is what the forward pass leaves allocated for backward (`attention_naive.json`):

| N | d | naive fwd / bwd (ms) | naive memory kept (MiB) | torch.compile fwd / bwd (ms) | torch.compile memory kept (MiB) |
|---|---|---|---|---|---|
| 1024 | 64 | 4.4 / 12.1 | 98 | 1.9 / 2.7 | 66 |
| 4096 | 16 | 65.2 / 188.1 | 1538 | 18.0 / 37.9 | 1026 |
| 4096 | 64 | 67.5 / 193.2 | 1544 | 20.0 / 43.6 | 1032 |
| 4096 | 128 | 75.6 / 209.1 | 1552 | 28.1 / 59.1 | 1040 |
| 8192 | 16 | OOM | | 71.0 / 402.4 | 4100 |
| 8192 | 64 | OOM | | OOM | |

The full table, with N from 256 and every head dim, is in `systems/results/tables.md`.

- **Memory barely depends on d; it is all N × N.** One 8 × 4096 × 4096 float32 matrix is 512 MiB.
  - Naive attention keeps three of them (1538 MiB) for backward: the raw scores (needed by the backward of the row max), the exponentials, and the normalized probabilities.
  - The compiled version fuses the softmax and keeps two (1026 MiB).
  - Q, K and V themselves are only 8 MiB at d = 64.
- **Naive attention runs out of memory at N = 8192.** It would keep 6 GiB for backward, and the forward pass briefly needs more N × N temporaries on top. The compiled version fits at d = 16 only.
- **`torch.compile` works on MPS.** It generates fused Metal kernels and makes attention about 3x faster forward and 3.5-5x faster backward at N = 4096. It still cannot change the O(N²) memory, because it has to store what the naive backward needs.

### 1.7 FlashAttention-2

**Algorithm** (`systems/flash_attention.py`, `systems/flash_metal.py`). Both implementations follow the FA2 paper. Attention is computed tile by tile.

- **Forward.**
  - For each block of query rows, loop over blocks of keys.
  - Keep a running row max m and a running denominator l. When a new key tile raises the max, rescale what has been summed so far by exp(m_old − m_new): the online softmax.
  - At the end, write the output O and one number per row: L = m + log l, the log-sum-exp.
- **Backward.**
  - Recompute each tile of probabilities exactly as P = exp(S − L). No N × N matrix was saved, and none is needed.
  - Use D = rowsum(dO ∘ O) in place of rowsum(P ∘ dP); the two are equal.
  - Then dV = Pᵀ dO, dP = dO Vᵀ, dS = P ∘ (dP − D), dQ = dS K / √d and dK = dSᵀ Q / √d.
- **Causal masking.** Query i sees keys 0..i, the same top-left convention as `F.scaled_dot_product_attention(is_causal=True)`. Tiles that lie entirely above the diagonal are skipped, not computed and masked, which halves the work.

**Metal kernels.** `torch.mps.compile_shader` compiles Metal Shading Language source at runtime and launches it on MPS tensors. It plays the role Triton plays in the course. There are three kernels; a threadgroup on Apple GPUs is the equivalent of a Triton program:

1. **Forward.** One threadgroup per (32-query tile, batch × head).
   - Threads copy K and V tiles cooperatively into on-chip threadgroup memory (32 KiB per threadgroup).
   - Each query row lives in registers, split across TPR = d/16 adjacent threads.
   - Dot products are finished with `simd_shuffle_xor`.
2. **dK/dV.** The same structure with key rows as the rows, looping over tiles of Q, dO, L and D.
3. **dQ.** Query rows looping over K/V tiles.

Splitting dK/dV and dQ into separate kernels avoids atomic additions, as in FA2.

Splitting each row over several threads was the important optimization. With one thread per row, a dK/dV thread holds four d-length vectors (k, v, dk, dv): 256 floats at d = 64. That exceeds the register budget and leaves few threads in flight. In a scratch sweep at N = 4096 (run while other jobs shared the GPU, and not part of the saved results), the backward pass went from roughly 740 ms with one thread per row to 45 ms with four.

**Correctness** (`tests/test_systems_flash.py`):

- Both implementations match a float64 reference to 1e-5 for O, L, dQ, dK and dV.
- Tested causal and non-causal; sizes that are not tile multiples (N = 1, 37, 129, 513, ...); Nq ≠ Nk; head dims 8 to 128; non-contiguous inputs; several tile sizes for the PyTorch version.
- A further test checks that autograd saves only five O(N d) tensors.

**Benchmark.** Causal, batch 1, one head, fp32, d = 64, in ms as forward / backward / forward+backward (`attention_flash.json`):

| N | naive | naive + torch.compile | F.sdpa (PyTorch's MPS kernel) | FA2 Metal (mine) | FA2 PyTorch tiles (mine) |
|---|---|---|---|---|---|
| 2048 | 2.8 / 6.7 / 9.5 | 0.9 / 1.6 / 2.5 | 0.5 / 3.0 / 3.5 | 0.8 / 1.6 / 2.4 | 37 / 76 / 113 |
| 4096 | 12.0 / 30.3 / 42.2 | 2.8 / 5.9 / 8.7 | 1.1 / 12.0 / 13.1 | 2.0 / 5.8 / 7.8 | 152 / 262 / 414 |
| 8192 | 43.8 / 106 / 150 | 10.0 / 23.4 / 33.4 | 3.2 / 46.1 / 49.3 | 7.4 / 22.5 / 29.9 | |
| 16384 | 173 / 448 / 621 | 41.8 / 99.1 / 141 | 11.7 / 192 / 204 | 29.3 / 88.8 / 118 | |
| 32768 | OOM | OOM | OOM | 115 / 346 / 460 | |
| 65536 | | | | 453 / 1348 / 1801 | |

Memory kept for backward (output plus saved tensors), same setting, in MiB:

| N | naive | naive + torch.compile | F.sdpa | FA2 Metal / FA2 PyTorch tiles |
|---|---|---|---|---|
| 4096 | 209 | 145 | 67 | 1.0 |
| 16384 | 3332 | 2308 | 1036 | 4.1 |
| 65536 | | | | 16.2 |

![FlashAttention-2 benchmark](../docs/systems_flash_attention.png)

The FA2 PyTorch-tiles line in the memory plot sits exactly under the Metal line: both keep only O and L.

The other head dims (16, 32 and 128) are in `systems/results/tables.md`.

**What the numbers show:**

- **Memory is the clear win.** The FA2 kernels keep O and L: (d + 1) floats per query, which is linear in N.
  - Every other implementation keeps at least one N × N matrix. F.sdpa's MPS backward stores the full attention matrix (1036 MiB at N = 16384 is one 16384² float32 matrix).
  - So under the 10.66 GiB cap, **only the FA2 kernel runs at N = 32768 and 65536.** At 65536 it keeps 16 MiB, where a single N × N matrix would be 16 GiB.
- **Forward+backward time.** At d = 64 the Metal kernel is level with `torch.compile` at N = 2048 and fastest from N = 4096 up. At N = 16384 it is 1.2x faster than `torch.compile`, 1.7x faster than F.sdpa and 5x faster than naive. At d = 16 the gap is much larger: at N = 16384 it is 5x faster than compiled naive (24 vs 131 ms) and 8x faster than F.sdpa.
- **Apple's F.sdpa forward is much faster than mine for d ≥ 32** (12 vs 29 ms at N = 16384, d = 64). PyTorch's MPS SDPA forward is a fused kernel that very likely uses the `simdgroup_matrix` hardware matrix units (I have not read its source). Mine does scalar float4 FMAs and spends two shuffles per dot product.
  - The win comes in **backward**: F.sdpa's MPS backward is not fused. It materializes the attention matrix and runs separate kernels, so it is slow (192 ms, against 89 ms for mine) and memory-hungry.
- **Where mine loses: d = 128.** Compiled naive beats it from N = 4096 up (195 vs 230 ms fwd+bwd at N = 16384), and F.sdpa's forward is 2.3x faster. At d = 128 only 32-row K/V tiles fit in threadgroup memory, each row is split over 8 threads (more shuffles), and the scalar FMA path wastes more of the hardware.
  - The fix would be to rewrite the inner products with `simdgroup_matrix` 8 × 8 tiles, which is what Apple's kernel and a real FA2 port would do.
- **The pure PyTorch version is the slowest of all** (414 ms at N = 4096), even though it does the same arithmetic. Every 64 × 64 tile is a few separate kernel launches issued from a Python loop, about 2,000 tile pairs at N = 4096 causal, so launch overhead dominates. Its value is as a readable, testable statement of the algorithm. Its memory use is the same as the Metal kernel's.

---

## 2. Distributed data parallel training

### 2.1 All-reduce with gloo on one machine

Float32 all-reduce, mean of 10 calls after 3 warm-up calls. For each call the time is the slowest rank's, since the all-reduce is only done when every rank has the result. Bus bandwidth is 2(n−1)/n × size / time, as NCCL reports it, which makes world sizes comparable (`allreduce.json`):

| processes | 1 MB | 10 MB | 100 MB | 1000 MB |
|---|---|---|---|---|
| 2 | 0.4 ms (2.6 GB/s) | 2.3 ms (4.3 GB/s) | 14.5 ms (6.9 GB/s) | 170 ms (5.9 GB/s) |
| 4 | 1.5 ms (1.0 GB/s) | 3.9 ms (3.9 GB/s) | 40.7 ms (3.7 GB/s) | 368 ms (4.1 GB/s) |
| 6 | 2.4 ms (0.7 GB/s) | 6.3 ms (2.6 GB/s) | 60.8 ms (2.7 GB/s) | 612 ms (2.7 GB/s) |

![gloo all-reduce latency](../docs/systems_allreduce.png)

- **Small tensors are latency-bound; large ones are bandwidth-bound.** From 1 MB to 1000 MB the time grows only 250-420x, not 1000x, because the fixed per-call cost (process synchronization, TCP round trips on loopback) is amortized.
- **More processes make it slower, even per byte.** All "ranks" share one memory system and 10 cores of two different speeds. Gloo moves data through TCP sockets on the loopback interface, so every byte is copied through the kernel's network stack, on the same cores and memory bandwidth that the reduction itself needs.
- **What it does not show.** On a GPU cluster each rank has its own NIC or NVLink, and bus bandwidth stays roughly constant as ranks are added. NCCL on H100s with NVLink reaches hundreds of GB/s, about 100x more than these 1-7 GB/s. These numbers say nothing about real interconnects.

### 2.2 DDP variants

The A1 model at the course's "small" size (129M parameters, 0.48 GB of fp32 gradients), float32 on CPU. Each rank processes 2 × 128 tokens per step and has 10/n CPU threads. Each step is split into three phases:

- **forward+backward**: for the overlapping variants this includes launching the asynchronous all-reduces from the gradient hooks.
- **blocking sync**: the all-reduce calls for naive and flat; waiting in `finish_gradient_synchronization()` for the overlapping variants. This is the communication that was not hidden behind computation.
- **optimizer**: the AdamW step.

`no_comm` skips synchronization entirely. It is not a correct training method, but it measures compute alone under the same CPU sharing. Times are the slowest rank's, mean ± standard deviation of 8 steps after 2 warm-up steps, in ms (`ddp_ws2.json`, `ddp_ws4.json`):

| variant | 2 ranks: step | 2 ranks: blocking sync | 4 ranks: step | 4 ranks: blocking sync |
|---|---|---|---|---|
| no_comm | 511 ± 30 | 0 | 748 ± 33 | 0 |
| naive (all-reduce each tensor after backward) | 594 ± 8 | 122 (20% of step) | 1109 ± 6 | 300 (27%) |
| flat (one all-reduce of all gradients) | 640 ± 23 | 173 (27%) | 1322 ± 233 | 365 (28%) |
| overlapped, per parameter | 533 ± 3 | 19 (4%) | 1014 ± 91 | 40 (4%) |
| overlapped, 1 MB buckets | 545 ± 22 | 19 (4%) | 1054 ± 32 | 57 (5%) |
| overlapped, 10 MB buckets | 543 ± 11 | 20 (4%) | 1035 ± 31 | 79 (8%) |
| overlapped, 100 MB buckets | 572 ± 8 | 35 (6%) | 1235 ± 414 | 120 (10%) |
| overlapped, 1000 MB buckets (= one bucket) | 632 ± 4 | 122 (19%) | 1323 ± 207 | 298 (23%) |
| overlapped per parameter + sharded optimizer | 560 ± 4 | 20 (4%) | 915 ± 19 | 53 (6%) |

![DDP step time, 2 ranks](../docs/systems_ddp_ws2.png)
![DDP step time, 4 ranks](../docs/systems_ddp_ws4.png)

Three 4-rank rows (flat, 100 MB and 1000 MB buckets) have large standard deviations even on the idle machine. Almost all of it is in the AdamW phase, which does not depend on the DDP variant (for example 479 ± 383 ms against about 330 ms in the other rows). A likely cause is that, with four processes on 4 performance and 6 efficiency cores, some steps run a rank's optimizer on the slower cores; I did not verify this.

The full breakdown, including forward+backward and optimizer times, is in `systems/results/tables.md`.

**What the numbers show:**

- **All variants train identically.** After the run every rank holds the same parameters (checked in the benchmark), and the tests show they match single-process training.
- **Overlap hides most of the communication.** Blocking sync drops from 120-175 ms (2 ranks) and 300-365 ms (4 ranks) to 19-80 ms with per-parameter overlap or 1-10 MB buckets. At 2 ranks, per-parameter overlap costs only 4% more per step than doing no communication at all (533 vs 511 ms).
- **But the step gets only about 10% faster than naive, because forward+backward gets slower.** It goes from about 317 to 360 ms at 2 ranks, and from 523 to 658 ms at 4 ranks. On a GPU cluster, overlap is nearly free: the backward pass runs on the GPU while the NIC moves data. Here gloo's communication threads run on the *same CPU cores* as the backward pass, so overlapping mostly moves time from one phase to another instead of removing it.
- **Flat is slower than naive** (640 vs 594 ms at 2 ranks, 1322 vs 1109 at 4). The model has 111 gradient tensors: most are 2.4 or 9.4 MB, plus two 31 MB embedding and output matrices and 25 tiny norm gains. Per-call latency (about 0.4 ms at 1 MB, 2 ranks) therefore adds up to well under the bandwidth cost of moving 0.48 GB. Meanwhile flattening and unflattening copy 0.48 GB twice. With hundreds of small tensors on a high-latency network, flattening would pay off.
- **Bucket size behaves as expected.**
  - One 1000 MB bucket cannot start until backward has finished, so it overlaps nothing: its blocking sync (122 ms) is the same as naive's (122 ms).
  - Small buckets (1 MB, or one per parameter) start communicating earliest and expose the least.
  - On a real cluster, too-small buckets would pay per-message latency. With loopback latency this low, the smallest buckets won here.
- **Choosing a bucket size in general.** With s the bucket size, a per-bucket latency α and bandwidth β, communication after the last gradient is ready is roughly α + s/β. The number of messages is roughly (model size)/s. The best s balances startup cost per message against how much work is left to overlap.

### 2.3 Optimizer state sharding (ZeRO stage 1)

`ShardedOptimizer(params, AdamW, lr=...)` gives each parameter to exactly one rank. Assignment is greedy by size, so shards are balanced. Each rank creates the wrapped optimizer with only its own parameters, so it stores AdamW's two moment tensors only for those. After the local step, each rank broadcasts the parameters it owns, as one flattened buffer per owner.

| | 2 ranks | 4 ranks |
|---|---|---|
| AdamW state per rank, unsharded | 0.958 GiB | 0.958 GiB |
| AdamW state per rank, sharded (largest rank) | 0.501 GiB | 0.273 GiB |
| peak process RSS, per-parameter DDP without / with sharding | 2.67 / 2.62 GiB | 2.61 / 2.28 GiB |
| step time without / with sharding | 533 / 560 ms | 1014 / 915 ms |
| optimizer phase without / with sharding | 159 / 197 ms | 344 / 271 ms |

- **The optimizer state shrinks as expected,** to about 1/n of its unsharded size; the shards are slightly uneven because whole tensors are assigned. The state bytes are counted from the optimizer's tensors, so they are exact.
- **Peak RSS** (the process's peak resident memory, measured with `getrusage`) dropped by 0.33 GiB at 4 ranks but only 0.05 GiB at 2. I did not isolate why. Two plausible contributors:
  - the broadcast's flattened copy of each owner's parameters (about 0.24 GiB at 2 ranks) is a temporary allocation at the same moment the state would have been;
  - RSS also counts memory the allocator has freed but kept.
  Tensor accounting is the reliable number here.
- **Step time.** The optimizer phase is local AdamW on 1/n of the parameters plus the broadcast of updated parameters. At 2 ranks the broadcast costs more than the halved AdamW saves (197 vs 159 ms), so the step is 5% slower. At 4 ranks each rank does a quarter of the AdamW work and the phase is faster (271 vs 344 ms), so the step is 10% faster. On one machine the broadcast competes for the same cores and memory; the trade-off would be different over a real network.

**What this section does and does not show.** Everything here is CPU processes on one laptop talking over loopback TCP. It shows that the four DDP schemes and ZeRO-1 are implemented correctly. It shows how communication volume, the number of messages and overlap trade off when communication and computation compete for the same cores. It does not predict GPU-cluster behavior. There, computation and communication use different hardware, so overlap is nearly free and bandwidth per link does not degrade as ranks are added.

---

## Tests

```bash
.venv/bin/python -m pytest tests/test_systems_flash.py tests/test_systems_ddp.py   # 79 tests, about 40 s
```

| Test | What it checks |
|---|---|
| `test_naive_attention_matches_sdpa` | the naive baseline equals `F.scaled_dot_product_attention`, causal and not |
| `test_flash_torch` (36 cases) | PyTorch FA2 vs a float64 reference for O, L, dQ, dK and dV: causal and non-causal, 6 shapes including N = 1, uneven sizes and Nq ≠ Nk, 3 tile sizes |
| `test_flash_metal` (16 cases) | Metal FA2 vs the same reference, including N = 513 with 8 batch × head pairs and Nq = 300, Nk = 1000 |
| saved tensors | autograd keeps only Q, K, V, O and L (no N × N tensor) |
| bf16 inputs | the PyTorch version accumulates in fp32 and returns bf16 |
| non-contiguous inputs, bad inputs | Metal matches PyTorch on transposed (B, H, T, d) views; rejects fp16, CPU tensors and d > 128 |
| `test_matches_single_process` (8 variants × world sizes 2 and 4) | naive, flat, per-parameter overlapped, three bucket sizes, sharded, and sharded + overlapped. Each rank starts from a *different* random initialization, so the test also checks the broadcast from rank 0. After 5 AdamW steps every rank must match one process trained on the full batch (atol 1e-5) |
| bucket counts | 1e-4 MB gives one bucket per tensor, 1000 MB gives one bucket, 0.02 MB something in between |
| sharded state | the ranks' optimizer states add up exactly to the unsharded state, and each rank holds at most 1.5/n of it |
| unused parameter | a parameter that gets no gradient does not deadlock the bucketed wrapper and receives a zero gradient |

## Reproduce

```bash
scripts/systems_run_all.sh        # every benchmark, then the tables and plots
```

or one at a time:

```bash
.venv/bin/python scripts/systems_mixed_precision.py
.venv/bin/python scripts/systems_profile.py
.venv/bin/python scripts/systems_benchmark_model.py warmup | timing | memory --sizes small
.venv/bin/python scripts/systems_benchmark_attention.py naive | flash
.venv/bin/python scripts/systems_benchmark_allreduce.py
.venv/bin/python scripts/systems_benchmark_ddp.py --world-size 2      # and 4
.venv/bin/python scripts/systems_report.py   # writes systems/results/tables.md and docs/systems_*.png
```

`systems_run_all.sh` sets the 10.66 GiB memory cap used here (`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6`). On an idle machine, set it to 1.0 to fit larger models. No packages beyond the repository's existing dependencies are needed.

## Limitations

- **One run per benchmark.** Each number is a mean over 8-10 steps of a single run, on a laptop that also ran the desktop and a browser. Run-to-run variation was not measured, except for the one loaded DDP run kept for comparison.
- **Memory cap.** "OOM" means "over 10.66 GiB", a cap I chose to keep the machine out of swap, not the 24 GB of the machine.
- **No real peak-memory counter on MPS.** "Pool" numbers are the allocator's total and overestimate the true peak. "Live" numbers are exact but taken at one moment, right after the forward pass.
- **The Metal FlashAttention kernel:**
  - supports float32 only;
  - needs a head dim that is a multiple of 4 and at most 128;
  - uses scalar float4 FMAs, not the `simdgroup_matrix` hardware matrix units, which is why Apple's fused forward beats it for d ≥ 32 and why it loses at d = 128;
  - computes D = rowsum(dO ∘ O) with a PyTorch op before the backward kernels, not inside them;
  - was tuned by hand on one machine (tile size 32 and TPR), not autotuned.
- **No Triton code** is included, since it cannot run here.
- **DDP:**
  - Distributed training runs only as CPU processes with gloo on one machine. It is a faithful test of correctness and of the algorithms' structure, but not of GPU-cluster performance (see the end of section 2.3).
  - The DDP benchmark uses 8 timed steps per variant. Three 4-rank rows have large variance, called out above.
- **Profiling** is a per-piece timing study, not a kernel timeline. Pieces run in isolation can behave slightly differently than inside the full model, for example because of cache state and overlap between kernels.
