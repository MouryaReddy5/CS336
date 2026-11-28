# CS336: Language Modeling from Scratch, on a MacBook

My implementation of all five assignments of Stanford's [CS336](https://stanford-cs336.github.io/) (Spring 2025). The course runs on H100 clusters; everything here was built, trained and measured on one MacBook (Apple M5, 24 GB) using PyTorch's MPS (Metal) backend, with MLX for fast generation in Assignment 5. Where the course setup could not be reproduced on a laptop, each assignment's README says what was changed and why.

| Assignment | What it covers | Headline result | Write-up |
|---|---|---|---|
| **1. Basics** | BPE tokenizer, Transformer LM, AdamW, training loop, all from tensor operations | 17.6M-parameter model trained on TinyStories in 37 minutes, validation loss 1.716 | below |
| **2. Systems** | Benchmarking and profiling, FlashAttention-2 (pure PyTorch and Metal kernels), four DDP variants, ZeRO-1 sharded optimizer | Correctness of every variant checked against a reference; timings on the M5 GPU and on gloo across CPU processes | [`systems/`](systems/README.md) |
| **3. Scaling laws** | IsoFLOP study of 28 models, Chinchilla approaches 2 and 3, prediction of a held-out budget | N_opt ∝ C^0.52 (approach 2) / C^0.47 (approach 3); predicted loss 1.794 (1.754–1.834) at 1e15 FLOPs, actual 1.808 | [`scaling/`](scaling/README.md) |
| **4. Data** | Common Crawl: HTML extraction, language ID, PII masking, harmful-content and quality classifiers, Gopher rules, exact and MinHash dedup | 5.9% of tokens survive the full pipeline; a model trained on filtered text has 45% lower perplexity on held-out filtered text than one trained on unfiltered text (an evaluation that favours it; see the caveats) | [`data_pipeline/`](data_pipeline/README.md) |
| **5. Alignment** | SFT and GRPO on GSM8K with Qwen2.5-0.5B, LoRA, MLX generation | GSM8K test accuracy: 12.1% zero-shot → 36.2% after SFT → **45.3% after GRPO** | [`alignment/`](alignment/README.md) |

Tests: `pytest` runs the suites for all five assignments (see [Tests](#tests)).

# Assignment 1: Basics

Every piece of a language model, built from scratch:

- a byte-level BPE tokenizer (training and encoding)
- a LLaMA-style Transformer
- the AdamW optimizer
- a cosine learning-rate schedule
- gradient clipping, data loading and checkpointing
- the training loop and text generation

The model is built only from PyTorch tensor operations and `nn.Parameter`. It does not use `nn.Linear`, `nn.Embedding`, `F.softmax`, `F.scaled_dot_product_attention`, `F.cross_entropy` or `torch.optim.AdamW`. Each component is tested against PyTorch's own version.

## Results

### Tokenizer
I trained a 10,000-token BPE vocabulary on the first 419 MB of TinyStories V2:
- **Speed and memory:** 5.8 s on 10 cores, with a peak memory of 0.13 GB in the main process.
- **Longest learned token:** `" accomplishment"` (15 bytes).
- **Compression:** the 419 MB of training text encodes to 101.9M tokens, about **4.12 bytes per token**. Decoding the validation set gives back the original text byte for byte.

### Language model
| | |
|---|---|
| Architecture | 4 layers, d_model 512, 16 heads, d_ff 1344, context 256, RoPE θ = 10,000 |
| Parameters | 17.6M non-embedding, 22.7M total |
| Training | 1,800 steps × 64 × 256 = **29.5M tokens**, AdamW (β = 0.9/0.95, weight decay 0.1), peak learning rate 2e-3 with 100 warmup steps then cosine decay to 2e-4, gradient clipping at 1.0, bf16 autocast |
| Hardware and time | Apple M5 GPU (MPS), **37 minutes**, about 13.3k tokens/s |
| **Validation loss** | **1.716 nats/token (perplexity 5.56)**, measured on 20 fixed batches (≈330k tokens) of the TinyStories validation set |

![Training and validation loss](docs/loss.png)

The model saw about 9% of the token budget the course suggests for this model (≈327M tokens on an H100), so its loss is higher than a full run would reach. The curve was still falling when training stopped.

### Samples
Prompt `Once upon a time`, temperature 0.8, top-p 0.9, seed 0. These are the first two samples, unedited:

> Once upon a time, there was a little girl named Lily. She had a big, unusual wardrobe that she loved to wear. Every day, she would wear her new wardrobe and dance around the room.
> One day, Lily went to the wardrobe to play. She met a talking cat who said, "I want to be your friend too!" Lily said, "Okay, I want to be your friend." The cat looked at Lily and thought for a moment. "I will be your friend," said the cat.
> Lily and the cat played together all day. They ran, jumped, and laughed. When the sun went down, Lily said, "Goodbye, cat!" The cat smiled and said, "I had fun today, Lily. I will come back to you soon." Lily smiled too, happy to have a new friend.

> Once upon a time, there was a little girl named Mia. She had a big, pretty hat. Mia loved her hat very much. She wore it every day.
> One day, Mia went to the park to play. She saw a boy named Tom. Mia was sad because she lost her hat. Tom wanted to help Mia find her hat. He said, "Let's go find your hat!"
> They walked and walked, and soon, they found the hat. Mia was so happy. She said, "Thank you, Tom! I will help you find your hat." They walked together, and they found the hat under a big tree.
> The big, mean bird was sad. It said, "You are a friend, Tom!" Mia and Tom helped the bird find his hat. They were all happy and became good friends.

The grammar and dialogue are fluent. Long-range consistency is weak: in the second story the hat is found twice, and a "mean bird" appears from nowhere. That is typical for a 17M-parameter model at this loss.

## What's implemented

| Component | File | Notes |
|---|---|---|
| BPE training | `minilm/bpe.py` | Splits on special tokens, GPT-2 regex pre-tokenization in parallel over file chunks, incremental pair counts with a max-heap |
| Tokenizer | `minilm/tokenizer.py` | Encode/decode, overlapping special tokens, streaming `encode_iterable` that matches `encode` exactly |
| Linear, Embedding | `minilm/model.py` | Truncated-normal init, no biases |
| RMSNorm | `minilm/model.py` | Computed in float32, then cast back |
| RoPE | `minilm/model.py` | Precomputed cos/sin buffers, works with any token positions |
| Softmax, attention | `minilm/model.py` | Max-subtracted softmax; scaled dot-product attention with a boolean mask |
| Multi-head self-attention | `minilm/model.py` | Causal mask, RoPE on queries and keys |
| SwiGLU FFN, pre-norm block, Transformer LM | `minilm/model.py` | Untied input and output embeddings |
| Generation | `minilm/model.py` | Temperature, nucleus (top-p), stop at end-of-text, sliding context window |
| Cross-entropy | `minilm/training.py` | Uses log-sum-exp, so it is stable for large logits |
| AdamW | `minilm/training.py` | Decoupled weight decay (Loshchilov & Hutter), bias correction |
| Cosine LR schedule, gradient clipping | `minilm/training.py` | Linear warmup, cosine decay, then a constant floor; clips the global L2 norm |
| Data loader, checkpoints | `minilm/training.py` | Random windows from a memory-mapped token array; saves and restores model, optimizer and step |

### BPE training
1. The corpus is split on `<|endoftext|>`, so no merge can cross a document boundary.
2. The file is cut into chunks that start at a special token. Each chunk is pre-tokenized in its own process with the GPT-2 regex.
3. Merging starts from the 256 single bytes and repeatedly merges the most frequent adjacent pair. Ties go to the lexicographically greater pair.

A naive trainer recounts every pair after every merge. This one only updates the words that contain the merged pair (found through a pair → words index). A max-heap with lazy deletion picks the next pair, so a merge costs time proportional to the words it touches, not to the whole vocabulary.

### Tokenizer encoding
- Each pre-token is merged in the order the merges were learned, and results are cached per pre-token.
- `encode_iterable` streams a file with constant memory and gives exactly the same ids as `encode`. This needs care: the GPT-2 regex can match whitespace runs that span lines, so naive line-by-line encoding is subtly wrong. The buffer is only flushed after a special token, or before the last regex match in a long stretch without one.

## Tests

```bash
uv venv --python 3.12 && uv pip install -e ".[all]"     # or ".[test]" for Assignment 1 only
.venv/bin/python -m pytest
```

Assignments 2–5 have their own test files (`tests/test_systems_*`, `test_scaling_*`, `test_data_*`, `test_alignment_*`), described in each README. The Assignment 1 suite has 44 tests, each checking a component against a reference:

| Test | Reference |
|---|---|
| BPE trainer | A slow, obviously correct trainer that recounts all pairs after every merge. Identical merges and vocab at several vocab sizes; the parallel file path is identical to the in-memory one. |
| Tokenizer | Loaded with GPT-2's real vocab and merges, encoding matches OpenAI's `tiktoken` exactly on ASCII, Unicode, emoji, whitespace runs and special tokens. Also round-trip decoding, streaming == batch (including a >1 MB stream cut at arbitrary points), overlapping special tokens, and save/load. |
| Linear, Embedding, RMSNorm, SwiGLU | `F.linear`, `F.embedding`, `F.rms_norm`, `F.silu` |
| Attention | `F.scaled_dot_product_attention(is_causal=True)`, plus a causality test: changing future tokens never changes earlier outputs |
| RoPE | The complex-number form of RoPE; norm preservation; `q_m · k_n` depends only on `m − n` |
| Cross-entropy, softmax | `F.cross_entropy`, `torch.softmax`, including logits around ±10⁴ |
| AdamW | `torch.optim.AdamW`: identical parameters after 100 steps |
| Gradient clipping | `torch.nn.utils.clip_grad_norm_` |
| LR schedule | Exact values at warmup, mid-cosine and the floor; non-increasing after warmup |
| End to end | The model overfits a single batch (loss > 3 → < 0.1); a checkpoint round-trips model, optimizer and step; greedy generation is deterministic and stops at end-of-text |

## Reproduce

```bash
scripts/download_data.sh 400          # TinyStories validation set + the first 400 MB of training text
python scripts/train_tokenizer.py data/TinyStoriesV2-GPT4-train.txt --vocab-size 10000 --out runs/tok
python scripts/tokenize_data.py data/TinyStoriesV2-GPT4-train.txt runs/tok runs/train.npy
python scripts/tokenize_data.py data/TinyStoriesV2-GPT4-valid.txt runs/tok runs/valid.npy
python scripts/train.py --train runs/train.npy --val runs/valid.npy --out runs/base \
    --steps 1800 --warmup 100 --lr 2e-3 --min-lr 2e-4 --eval-every 100 --amp bf16
python scripts/plot.py runs/base docs/loss.png
python scripts/generate.py runs/base --prompt "Once upon a time" --temperature 0.8 --top-p 0.9
```

Run `scripts/download_data.sh` without an argument to fetch the full 2.2 GB training file.

## Layout

```
minilm/               Assignment 1: the language model and training code
systems/              Assignment 2: FlashAttention-2, DDP, sharded optimizer, benchmarks
scaling/              Assignment 3: IsoFLOP sweep and scaling-law fits
data_pipeline/        Assignment 4: Common Crawl filtering
alignment/            Assignment 5: SFT and GRPO
minilm/bpe.py         BPE training
minilm/tokenizer.py   Tokenizer (encode / decode / streaming)
minilm/model.py       Model components and TransformerLM.generate
minilm/training.py    Loss, AdamW, LR schedule, clipping, data loader, checkpoints
scripts/              Download, tokenizer training, tokenization, training, plotting, sampling
tests/                pytest suite
docs/                 Plots for every assignment
```

## References

- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (2016): BPE
- Radford et al., *Language Models are Unsupervised Multitask Learners* (2019): byte-level BPE, GPT-2
- Vaswani et al., *Attention Is All You Need* (2017)
- Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Shazeer, *GLU Variants Improve Transformer* (2020)
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2019)
- Eldan & Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* (2023)
- Stanford CS336, Spring 2025: [course site](https://stanford-cs336.github.io/)
