# Assignment 5: teaching a small model to reason on GSM8K with SFT and GRPO

Assignment 5 of the course fine-tunes a base model to solve math problems in the DeepSeek-R1-Zero format (`<think> … </think> <answer> … </answer>`). It does this first with supervised fine-tuning (SFT) and then with reinforcement learning from a verifiable reward (GRPO). The course setup uses Qwen2.5-Math-1.5B, the MATH dataset, vLLM for generation, and an H100. I ran the same pipeline on a MacBook (Apple M5, 24 GB), so several parts are scaled down or swapped out. They are all listed under "How this differs from the course setup".

Every number here comes from a script in this repository. The per-question outputs are in `runs/alignment_eval/` (not committed) and the summaries are in [`results/`](results/).

## Result

Qwen2.5-0.5B (base) on the full GSM8K test set (1,319 questions), greedy decoding, at most 512 new tokens:

| Model | Accuracy | Valid format | Mean response tokens |
|---|---|---|---|
| Base, r1_zero prompt, zero-shot | 12.1% | 59.0% | 210 |
| Base, 4-shot GSM8K prompt (reference point) | 32.5% | 92.7% | 111 |
| SFT on GSM8K reference solutions (1 epoch, LoRA) | 36.2% | 97.7% | 108 |
| **GRPO from the base model (100 steps, LoRA)** | **45.3%** | **98.0%** | 175 |

- **GRPO** more than triples the zero-shot accuracy of the base model, and beats both SFT and the few-shot baseline. It used no reference solutions, only the reward "is the final answer right".
- **SFT** mostly fixes the format, but adds only 4 points of accuracy over the few-shot prompt.
- Both runs start from the base model. GRPO was not run on top of the SFT model.

![GRPO training](../docs/alignment_grpo.png)

![SFT training](../docs/alignment_sft.png)

## Setup

| | |
|---|---|
| Model | Qwen/Qwen2.5-0.5B, base (not instruct), bf16 weights |
| Prompt | The course's r1_zero prompt. The model continues after `Assistant: <think>`, and generation stops at `</answer>` |
| Reward | 1 if the response has the `… </think> <answer> … </answer>` format **and** the answer matches the ground truth, else 0. `alignment/grader.py` normalizes numbers (commas, units, `$`, trailing `.0`, fractions) before comparing |
| Data | GSM8K. `train` = 6,973 questions, `val` = 500 questions held out from the GSM8K train split (seed 0), `test` = the official 1,319. The test set was used only for the final table above |
| Fine-tuning | LoRA, rank 64, α = 64, on every attention and MLP projection (q, k, v, o, gate, up, down). Gradient checkpointing |
| Generation | MLX on the GPU. The PyTorch policy's merged weights are copied into an MLX copy of the model before each rollout batch |

**SFT** (`scripts/alignment_train_sft.py`): one epoch over all 6,973 training questions.
- **Targets:** the response is the GSM8K reference solution (calculator annotations removed) followed by `</think> <answer> N </answer>`.
- **Training:** batch 32, which is 218 steps. Learning rate 1e-4 with 5% warmup and cosine decay to 10%. The loss is the mean negative log-likelihood per response token.
- **Time:** 82 minutes.

**GRPO** (`scripts/alignment_train_grpo.py`): 100 steps.
- **Rollouts:** each step samples 16 training questions and 8 responses per question (temperature 1.0, at most 320 tokens).
- **Advantages:** each response's reward minus its group's mean, divided by the group's standard deviation.
- **Update:** one optimizer step on the GRPO-clip objective (ε = 0.2), averaged per sequence with `masked_mean`. Constant learning rate 3e-5 after 5 warmup steps; gradients clipped at 1.0.
- **Time:** 142 minutes, most of it in the first steps, when responses were long and badly formed.

Both runs were evaluated every 25–50 steps on the first 200 validation questions with greedy decoding.

## What happened during GRPO

Averages over 10-step windows of the training log (`runs/alignment_grpo/log.jsonl`):

| Steps | Train reward | Valid format | Groups with any signal | Entropy (nats/token) | Response tokens | Truncated |
|---|---|---|---|---|---|---|
| 1–10 | 0.02 | 50% | 15% | 1.19 | 106 | 8% |
| 21–30 | 0.35 | 85% | 71% | 0.41 | 152 | 8% |
| 46–55 | 0.46 | 86% | 66% | 0.18 | 172 | 12% |
| 71–80 | 0.56 | 98% | 53% | 0.10 | 154 | 2% |
| 91–100 | 0.58 | 95% | 61% | 0.12 | 168 | 4% |

Validation accuracy (200 questions): 19% at step 0, 52.5% at 25, 57% at 50, 54% at 75, 64.5% at 100.

- **Format came first.** In the first steps almost every group of 8 got reward 0, so 85% of groups had identical rewards, zero advantage and no gradient. The few groups with a signal rewarded the right format. Format validity went from 50% to 85% within about 25 steps, and accuracy rose with it.
- **Entropy collapsed.** Per-token entropy fell from 1.2 to about 0.1 nats. The policy became nearly deterministic at temperature 1.0. This is the usual behaviour of GRPO without an entropy bonus or KL penalty. It did not stop the reward from rising within 100 steps, but it means later steps explore less: by the end, about 40% of groups again had identical rewards.
- **Responses got longer, then settled.** The mean grew from about 106 to 170 tokens. In the last step, correct responses averaged 150 tokens and wrong ones 214. On the test set GRPO writes 175 tokens on average, against 108 for SFT.
- **Clipping was rare.** With one optimizer step per rollout batch, the policy that generated the samples is the policy being updated, except for small numerical differences between MLX and PyTorch. Only about 0.3% of tokens hit the clip. The clip would matter more with several epochs per rollout batch.

## What changed in the answers

Across the 1,319 test questions:
- **GRPO vs. base:** GRPO answers 486 questions that the base model got wrong. It loses 47 that the base model got right.
- **GRPO vs. SFT:** 239 questions are right only after GRPO, and 119 are right only after SFT. The two methods fix partly different questions.

One example (test question 1107). The ground truth is 360.

> *How many girls are in the school if 40% of a school population is made up of 240 boys?*

**Base model** (no answer; it loops until the token limit):
```
240 boys </think> <think> 40% </think> <think> 0.4 </think> <think> 0.4 * 240 </think> <think> 96 </think> <think> 240 boys </think> <think> 40% </think> …
```

**SFT** (the right format, with GSM8K's terse style, and the wrong reasoning):
```
If 40% of the school population is made up of 240 boys, then 100% of the school population is made up of 240/40 = 6 boys. …
</think> <answer> 6 </answer>
```

**GRPO** (it sets up an equation; the base model's habit of writing one `<think>` block per step has survived):
```
Let the total population be x </think> <think> We know that 40% of the population is 240 boys </think> <think> So, 0.4x = 240 </think>
<think> Solving for x, we get x = 240 / 0.4 = 600 </think> … <think> the number of girls is x - 240 = 600 - 240 = 360 </think> <answer> 360 </answer>
```

GRPO did not teach a new writing style. It kept the base model's own style and made it more careful: it now converts units and states intermediate quantities. In test question 190, it computes "3 hours is equal to 3 x 60 = 180 minutes", where the base model and SFT both multiply hours by a per-minute rate. SFT, by contrast, copies the style of the GSM8K reference solutions. Those are short and assume a calculator, which may be part of why it helps a 0.5B model less.

## Validation and test accuracy differ

Every model scores higher on the validation questions than on the test set, including the base model before any training:

| Model | Validation (200 q) | Test (1,319 q) |
|---|---|---|
| Base | 19.0% | 12.1% |
| SFT (final) | 48.0% | 36.2% |
| GRPO (final) | 64.5% | 45.3% |

Since the gap is there before training, it is not overfitting to the validation set: no checkpoint or hyperparameter was chosen using it. I have not tested the explanations, but three fit:
- **Noise.** 200 questions give a standard error of about 3.5 points, which covers part of the gap but not all of it.
- **Different distributions.** The validation questions come from the GSM8K train split, and the training data come from that split too. The train and test splits may not be equally hard.
- **Contamination.** The GSM8K train split is likely to be in Qwen2.5's pretraining data.

So the validation curves are good for comparing checkpoints within a run. The numbers to quote are the test numbers.

## How this differs from the course setup

| Course | Here | Why |
|---|---|---|
| Qwen2.5-Math-1.5B | Qwen2.5-0.5B (base) | Memory and time on a laptop |
| MATH | GSM8K | Short answers that grade reliably, with a matching reference solution for SFT |
| Full fine-tuning | LoRA rank 64 | Full-precision AdamW state for all weights does not fit next to generation |
| vLLM | MLX (`alignment/generation.py`) | vLLM needs CUDA. MLX runs on the Mac's GPU and shares its memory |
| SFT on R1-style reasoning traces | SFT on GSM8K's own solutions | No traces for GSM8K. The course also asks for SFT on filtered correct samples ("expert iteration"), which I did not run |
| 200 GRPO steps, 256 rollouts per step | 100 steps, 128 rollouts per step | Time: 100 steps took 2.4 hours |

Memory: generation and training share the 24 GB of unified memory. PyTorch is capped at 8 GB (`alignment/policy.py`, `limit_memory`) and MLX at 3 GB. To fit training under that cap, it uses:
- gradient checkpointing;
- log-probabilities computed 256 tokens at a time, so the full vocabulary-sized logits tensor is never held for a whole sequence;
- token-budgeted microbatches of at most 640 tokens.

## Limitations

- **One seed per method.** Run-to-run variance was not measured. Differences of a few points between methods should not be over-read; the gaps in the main table (9 points between SFT and GRPO, 33 points over zero-shot) are much larger than that.
- **No hyperparameter search.** The learning rates, LoRA rank and group size come from the course handout and from short smoke tests, not a sweep.
- **Short GRPO run.** Validation accuracy was still rising at step 100 (57% at step 50, 64.5% at step 100), so this is not a converged result.
- **No SFT → GRPO run** and no expert iteration, both of which the course covers.
- **Only exact-answer reward.** The reward does not check the reasoning, so an answer reached by faulty reasoning still gets reward 1.

## Reproduce

```bash
export PYTHONPATH=.
python scripts/alignment_eval.py --model Qwen/Qwen2.5-0.5B --name base_r1_zero_test
python scripts/alignment_eval.py --model Qwen/Qwen2.5-0.5B --name base_fewshot4_test --prompt fewshot
python scripts/alignment_train_sft.py --out runs/alignment_sft --eval-n 200                 # ~80 min
python scripts/alignment_eval.py --model runs/alignment_sft/final --name sft_r1_zero_test
python scripts/alignment_train_grpo.py --out runs/alignment_grpo --eval-n 200              # ~2.5 h
python scripts/alignment_eval.py --model runs/alignment_grpo/final --name grpo_r1_zero_test
python scripts/alignment_plot.py
pytest tests/test_alignment_*.py
```

Training resumes from the last saved state if interrupted.

## Code

| File | What it does |
|---|---|
| `alignment/grader.py` | Answer extraction and normalization, and the format and answer rewards |
| `alignment/data.py` | GSM8K loading, the train/val/test split, the r1_zero and few-shot prompts |
| `alignment/sft.py` | Tokenizing prompt and response with a response mask, per-token log-probabilities and entropy (chunked), the SFT microbatch step |
| `alignment/grpo.py` | Group-normalized advantages, the policy-gradient losses (no baseline, REINFORCE with baseline, GRPO-clip), `masked_mean`, the GRPO microbatch step |
| `alignment/lora.py` | A minimal LoRA layer, and merging the adapters back into full weights for generation and saving |
| `alignment/generation.py` | Batched sampling with MLX, and copying PyTorch weights into the MLX model |
| `alignment/policy.py` | Model loading, memory caps, learning-rate schedule, checkpoints, logging |
| `alignment/evaluate.py` | Generate, grade and summarize a split |
| `tests/test_alignment_*.py` | Tests for the grader, the SFT and GRPO functions against hand-computed values, LoRA merging, and that the MLX copy matches the PyTorch model after a weight sync |

## References

- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025)
- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024): GRPO
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021): GSM8K
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
