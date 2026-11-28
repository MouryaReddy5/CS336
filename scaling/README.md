# Assignment 3: a small IsoFLOP scaling study on TinyStories

In the course, Assignment 3 has students query a training API. They spend a fixed FLOP budget on models of their choice, fit scaling laws, and predict the compute-optimal model for a large budget. That API isn't available outside the course, so I ran the whole study myself:
- **Hardware:** a MacBook (Apple M5, 24 GB, PyTorch MPS).
- **Models and data:** models from the A1 code (`minilm/`), trained on TinyStories with the A1 tokenizer (10k BPE vocabulary).

Every number here comes from a script in this repository. Raw per-run results are in [`results/isoflop_runs.csv`](results/isoflop_runs.csv) and the fits in [`results/fits.json`](results/fits.json).

## Result in one paragraph

I trained 28 models across four compute budgets (1e13 to 3e14 FLOPs).
- **Fitted exponent:** compute-optimal model size grows as **N_opt ∝ C^0.52**. The IsoFLOP-parabola method (Chinchilla's approach 2) gives this, with a bootstrap 5–95% range of 0.43–0.72. The parametric loss fit (approach 3) gives 0.47, with a range of 0.39–0.53.
- **Prediction:** I used the fit to predict the best model and its loss at 1e15 FLOPs, a budget not used in any fit. It chose a 5.8M-parameter model trained on 28.9M tokens and predicted a validation loss of **1.794** (5–95% range 1.754–1.834).
- **Check:** training that model gave **1.808**. That is within the predicted range, and 0.8% above the point estimate.

## Setup

| | |
|---|---|
| Model | The A1 Transformer (pre-norm, RMSNorm, RoPE, SwiGLU, untied output head). Shapes are named `d_model x layers`; head size is 32 and d_ff ≈ 8/3·d_model |
| Data | TinyStories V2 (first 419 MB of the training text, ~102M tokens), context 256, batch 32 |
| Parameters N | Non-embedding parameters as A1's `num_params()` counts them: the input embedding lookup is excluded and the output head is included. See "Counting N changes the answer" below |
| Compute C | C = 6·N·D. Each run trains on D = C / (6N) tokens |
| Schedule | AdamW (β = 0.9/0.95, weight decay 0.1), 5% linear warmup, cosine decay to 10% of peak exactly at the last step, gradient clipping at 1.0, bf16 autocast |
| Learning rate | lr = min(1e-2, 1.024 / d_model), from a learning-rate probe (below) |
| Evaluation | Final loss on the same fixed 524,288-token slice of the TinyStories validation set for every run |

Every run decays its learning rate fully by its own last step (`scaling/train_run.py`). If short runs were instead cut out of one long schedule, they would look worse than they really are. That is the flaw Hoffmann et al. pointed out in Kaplan et al.'s fixed-schedule analysis.

### Learning rate: one fixed value would bias the result

A probe at C = 1e14 with four fixed learning rates (final validation loss):

| Shape | 1e-3 | 2e-3 | 4e-3 | 8e-3 |
|---|---|---|---|---|
| 128x3 (1.9M) | 2.848 | 2.584 | 2.413 | **2.347** |
| 320x5 (9.6M) | 3.233 | 2.986 | **2.967** | 3.150 |

The best learning rate falls as width grows. Any single value would favour one end of the size range and move the IsoFLOP minimum. So each run uses a width-scaled rate, which is approximately the μP observation that Adam's best hidden-layer rate falls as 1/width. This adds a modelling choice of its own: at small budgets, the optimum could still move with a different learning-rate rule.

### The grid was extended adaptively

The first 3e13 profile had its lowest loss at its smallest model, so the minimum wasn't bracketed. I added smaller shapes (32x2, 48x2) and a 1e13 budget, and centred the later budgets on smaller models. Every run that was trained is in the CSV and in the fits. None were dropped.

## Results

![IsoFLOP profiles](../docs/scaling_isoflop.png)

### IsoFLOP minima (approach 2)

For each budget I fit a parabola of loss against log N; its vertex gives N_opt and D_opt = C / (6·N_opt).

| C (FLOPs) | Runs | N_opt | D_opt | Tokens per parameter | Loss at vertex |
|---|---|---|---|---|---|
| 1e13 | 6 | 0.42M | 4.0M | 9.5 | 3.259 |
| 3e13 | 8 | 0.75M | 6.6M | 8.8 | 2.789 |
| 1e14 | 8 | 1.50M | 11.1M | 7.5 | 2.340 |
| 3e14 | 6 | 2.38M | 21.0M | 8.8 | 2.024 |

Power-law fits to the four vertices:
- **Model size:** N_opt ∝ C^**0.517**. Bootstrap 5–95% range: 0.43–0.72, from 2,000 resamples of runs within each budget; 88 resamples gave a non-convex parabola and were discarded.
- **Data:** D_opt ∝ C^**0.483** (0.28–0.57). The two exponents sum to 1 by construction.
- **Robustness:** leaving out one budget at a time gives exponents of 0.50, 0.52, 0.51 and 0.55.

![Compute-optimal N and D](../docs/scaling_opt.png)

### Parametric fit (approach 3)

Fitting L(N, D) = E + A/N^α + B/D^β to all 28 runs:
- **Method:** Huber loss on log L, minimized from a 900-point grid of starting values, as in Hoffmann et al.
- **Fitted values:** E = 0.95, α = 0.47, β = 0.43, A = 519, B = 775.
- **Fit quality:** RMS residual in log loss is 0.013; the largest is 0.038.
- **Implied exponent:** N_opt ∝ C^(β/(α+β)) = C^**0.47**, with a bootstrap range of 0.39–0.53 over 200 resamples.

### The prediction, and the check

| | Value |
|---|---|
| Budget | 1e15 FLOPs, about 3x the largest fitted budget |
| Predicted N_opt | 4.6M (approach 2, 5–95%: 3.8–7.4M), 4.1M (approach 3) |
| Shape trained | 256x4, N = 5.77M, the nearest shape in the ladder; D = 28.9M tokens |
| Predicted loss for that shape (approach 3) | **1.794** (5–95%: 1.754–1.834) |
| **Actual loss** | **1.808** (34 minutes of training) |

![Predicted vs. actual](../docs/scaling_prediction.png)

The parametric fit predicted the held-out run within its uncertainty. By contrast, a plain power law fitted to the vertex losses (L_opt ∝ C^-0.14) predicts 1.70, which is too optimistic. That law has no irreducible-loss term E, so it keeps falling at a constant rate in log-log space while the real curve flattens. This is why the parametric form includes E.

I didn't extrapolate 10x as planned. At this model size 1e15 already takes 34 minutes, and 3e15 would not have fit the time budget.

## Discussion

**How the exponents compare with the literature.** Hoffmann et al. (Chinchilla) found N_opt ∝ C^0.50 and D_opt ∝ C^0.50: grow parameters and data equally. Kaplan et al. found N_opt ∝ C^0.73, which says to spend most extra compute on parameters. The two estimates here, 0.52 and 0.47, are close to Chinchilla's equal split, and their uncertainty ranges exclude 0.73.

**Counting N changes the answer.** If N counts only the Transformer blocks, leaving out the output head as Kaplan et al. did, the same 28 runs give an approach-2 exponent of **0.88** instead of 0.52, and an approach-3 exponent of 0.58 instead of 0.47. At these sizes the output head (vocab 10,000 × d_model) is a large share of the parameters: 2.56M of 5.77M in the check model. This matches later analyses that trace much of the Kaplan–Chinchilla disagreement to how parameters were counted at small scale (Pearce & Song 2024; Porian et al. 2024).

**Tokens per parameter.** The optimum here is about 8–9 tokens per parameter, below Chinchilla's ~20. With this few runs, that number shouldn't be over-read. It depends on the learning-rate rule, the schedule, and TinyStories being a narrow, easy distribution.

## Limitations

- **Tiny scale.** Models are 0.35M–9.6M parameters, and budgets span 1.5 orders of magnitude. Scaling-law fits at this scale are fragile, and the bootstrap ranges are wide.
- **One dataset.** TinyStories is low-entropy and homogeneous. The exponents describe this setup, not language modelling in general.
- **Few points per budget.** There are 6–8 runs per budget and one seed each. Run-to-run noise was not measured, so the bootstrap reflects only how the fit depends on which runs are included.
- **The learning-rate rule is a choice.** It was set from an 8-run probe at one budget.
- **Shared hardware.** Timings in the CSV were measured while other jobs used the GPU. Losses are not affected.

## Reproduce

```bash
export PYTHONPATH=.
python -m scaling.sweep --group iso --budgets 1e13 3e13 1e14 3e14      # 28 runs; finished runs are skipped
python scripts/scaling_analyze.py --predict 1e15                       # fits, plots, chosen shape
python -m scaling.sweep --group extrapolation --budgets 1e15 --shapes 256x4
python scripts/scaling_analyze.py --predict 1e15                       # adds the check run to the plots
pytest tests/test_scaling_fit.py
```

`scripts/scaling_probe.py` measures throughput per shape, and `scripts/scaling_queue.sh` records the order the runs were actually queued in.

## Code

| File | What it does |
|---|---|
| `scaling/shapes.py` | The model-shape ladder, parameter counts (checked against the real model in a test) and FLOP accounting |
| `scaling/train_run.py` | One resumable training run of a given shape for a given number of tokens |
| `scaling/sweep.py` | The IsoFLOP grid (`PLAN`) and the width-scaled learning rate |
| `scaling/fit.py` | Parabola vertices, power laws, bootstrap, and the Huber fit of L(N, D) |
| `scripts/scaling_analyze.py` | Fits, plots, prediction |
| `tests/test_scaling_fit.py` | 8 tests: the fitting code recovers known exponents and parameters from synthetic data, with and without noise |

## References

- Kaplan et al., *Scaling Laws for Neural Language Models* (2020)
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022)
- Pearce & Song, *Reconciling Kaplan and Chinchilla Scaling Laws* (2024)
- Porian et al., *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* (2024)
- Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* (2022): μP
