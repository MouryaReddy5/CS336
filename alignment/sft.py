"""SFT helpers (assignment section 4).

Function names and signatures follow the assignment's adapters, so they can be
read side by side with the handout.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def tokenize_prompt_and_output(prompt_strs: list[str], output_strs: list[str], tokenizer) -> dict[str, torch.Tensor]:
    """Tokenize prompts and outputs separately, concatenate, and build a response mask.

    For each pair the token sequence is ``prompt_ids + output_ids``. All
    sequences are right-padded to the longest one, then shifted for
    next-token prediction:

    * ``input_ids`` = sequence[:-1]   shape (B, max_len - 1)
    * ``labels``    = sequence[1:]    shape (B, max_len - 1)
    * ``response_mask[i, t]`` is True iff ``labels[i, t]`` is an output token
      (not prompt, not padding).

    Tokenizing the two parts separately (rather than the concatenated string)
    makes the prompt/response boundary exact. The price is that the merge
    across the boundary may differ from tokenizing the joined string; the
    prompt here ends with "<think>" and the response starts with a space, so
    the two are tokenized identically in practice.
    """
    prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]
    seqs = [p + o for p, o in zip(prompt_ids, output_ids)]
    max_len = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    full = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.bool)
    for i, (p, s) in enumerate(zip(prompt_ids, seqs)):
        full[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, len(p) : len(s)] = True
    return {"input_ids": full[:, :-1], "labels": full[:, 1:], "response_mask": mask[:, 1:]}


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the next-token distribution at every position, (..., V) -> (...).

    H = -sum_v p_v log p_v with log p = z - logsumexp(z), which rearranges to
    H = logsumexp(z) - sum_v p_v z_v. Using logsumexp keeps it finite for very
    large or very negative logits, where computing log(softmax(z)) directly
    would hit log(0).
    """
    logits = logits.float()
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    return lse - (probs * logits).sum(dim=-1)


def get_response_log_probs(
    model, input_ids: torch.Tensor, labels: torch.Tensor, return_token_entropy: bool = False,
    chunk_tokens: int = 256,
) -> dict[str, torch.Tensor]:
    """Per-token log p(labels[t] | input_ids[:t+1]) under ``model``, shape (B, T).

    Memory. The output layer maps each position to 152k vocabulary logits;
    for a microbatch of 1,280 tokens the float32 logits alone are 0.8 GB, and
    cross-entropy and its backward need several such buffers. So the
    transformer body runs once, and the output layer plus log-softmax runs on
    ``chunk_tokens`` positions at a time under activation checkpointing:
    only one chunk of logits is alive at a time, and backward recomputes it.
    The result is identical to ``log_softmax(model(input_ids).logits)``
    gathered at ``labels`` (tested), computed in float32 even under bf16.

    Token entropy is a diagnostic (it isn't in any loss here), so it is
    returned without a graph.
    """
    hidden = model.model(input_ids).last_hidden_state  # (B, T, H)
    head = model.get_output_embeddings()
    B, T, H = hidden.shape
    flat_h = hidden.reshape(B * T, H)
    flat_y = labels.reshape(B * T)

    def chunk_log_probs(h, y):
        return -F.cross_entropy(head(h).float(), y, reduction="none")

    lps, ents = [], []
    for i in range(0, B * T, chunk_tokens):
        h, y = flat_h[i : i + chunk_tokens], flat_y[i : i + chunk_tokens]
        if torch.is_grad_enabled():
            lps.append(checkpoint(chunk_log_probs, h, y, use_reentrant=False))
        else:
            lps.append(chunk_log_probs(h, y))
        if return_token_entropy:
            with torch.no_grad():
                ents.append(compute_entropy(head(h.detach())))
    out = {"log_probs": torch.cat(lps).reshape(B, T)}
    if return_token_entropy:
        out["token_entropy"] = torch.cat(ents).reshape(B, T)
    return out


def masked_normalize(
    tensor: torch.Tensor, mask: torch.Tensor, normalize_constant: float, dim: int | None = None
) -> torch.Tensor:
    """Sum ``tensor`` over positions where ``mask`` is True, divided by a constant.

    ``dim=None`` sums over all elements. Masked-out entries are excluded with
    ``where`` rather than multiplied by 0, so a NaN or inf in a padding
    position cannot leak into the result.
    """
    masked = torch.where(mask.bool(), tensor, torch.zeros_like(tensor))
    total = masked.sum() if dim is None else masked.sum(dim=dim)
    return total / normalize_constant


def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Negative log-likelihood of the response tokens for one microbatch, then backward.

    loss = mean over the microbatch of [ -sum_t log p(response token t) / normalize_constant ],
    divided by ``gradient_accumulation_steps`` so that the gradients summed
    over all microbatches of an optimizer step equal the gradient of the mean
    loss over the full batch.
    """
    per_example = -masked_normalize(policy_log_probs, response_mask, normalize_constant, dim=-1)
    loss = per_example.mean() / gradient_accumulation_steps
    loss.backward()
    num_tokens = response_mask.sum()
    metadata = {
        "nll_per_token": (-masked_normalize(policy_log_probs, response_mask, 1.0) / num_tokens.clamp(min=1)).detach(),
        "num_response_tokens": num_tokens.detach(),
    }
    return loss.detach(), metadata
