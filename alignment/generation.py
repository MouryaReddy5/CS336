"""Fast batched generation with MLX, standing in for vLLM.

The course samples rollouts with vLLM and trains with PyTorch, copying the
policy weights into vLLM after every optimizer step
(``load_policy_into_vllm_instance``). There is no vLLM on Apple silicon, so
this module plays the same role with MLX:

* ``MLXGenerator`` holds a bf16 MLX copy of the model and samples from it with
  ``mlx_lm``'s continuous-batching ``BatchGenerator`` (a finished sequence
  leaves the batch at once, instead of generating padding until the longest
  sequence is done, as HF ``generate`` does).
* ``load_torch_weights`` copies the PyTorch policy's weights into that copy.

On the M5, at 256 sequences x 256 new tokens, this measured ~3,070 tokens/s
versus ~1,200 for HF ``generate`` on MPS with left padding (~1,700 at its best
batch size of 64). tests/test_alignment_generation.py checks that after a
weight sync the MLX model's logits match the PyTorch model's and that greedy
outputs agree.

What the sampler sees is the policy rounded to bf16; the trainer keeps fp32
master weights. Log-probabilities used for training are always recomputed
with PyTorch, never taken from the sampler, as in the course.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten
from mlx_lm import load as mlx_load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler


@dataclass
class Generation:
    text: str  # response text, truncated just after the first stop string (inclusive)
    num_tokens: int  # tokens the sampler produced (before text truncation)
    finish_reason: str  # "stop" (stop string), "eos" or "length"


def _torch_to_mx_bf16(t: torch.Tensor) -> mx.array:
    # NumPy has no bfloat16, so move the raw 16-bit patterns through int16 and
    # reinterpret them on the MLX side. This copies once and loses nothing.
    bits = t.detach().to(torch.bfloat16).cpu().contiguous().view(torch.int16).numpy()
    return mx.array(bits).view(mx.bfloat16)


class MLXGenerator:
    def __init__(self, model_path: str, hf_tokenizer):
        """``model_path`` is an HF hub id or a local directory written by ``save_pretrained``."""
        self.model, wrapper = mlx_load(model_path)
        # Always sample in bf16, whatever dtype the checkpoint was saved in,
        # so that every model is evaluated at the same precision.
        self.model.set_dtype(mx.bfloat16)
        self.model.eval()
        self.tokenizer = hf_tokenizer  # the same tokenizer the trainer uses
        self.eos_token_ids = sorted(wrapper.eos_token_ids)
        self._param_names = {k for k, _ in tree_flatten(self.model.parameters())}

    def load_torch_weights(self, torch_model: torch.nn.Module) -> None:
        """Copy a PyTorch (HF) model's weights into the MLX model, in bf16."""
        self.load_state_dict(torch_model.state_dict())

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Copy HF-named weights into the MLX model, in bf16.

        Names match one to one (both follow the HF checkpoint layout). With
        tied embeddings the MLX model has no ``lm_head`` and reuses
        ``embed_tokens``, so an HF ``lm_head.weight`` (the same tensor) is
        skipped. ``strict=True`` makes any other mismatch an error, so a
        partial sync cannot go unnoticed.
        """
        weights = []
        for name, tensor in state_dict.items():
            if name not in self._param_names:
                if name == "lm_head.weight" and "lm_head.weight" not in self._param_names:
                    continue
                raise KeyError(f"torch parameter {name} has no MLX counterpart")
            weights.append((name, _torch_to_mx_bf16(tensor)))
        self.model.load_weights(weights, strict=True)
        mx.eval(self.model.parameters())

    def generate(
        self,
        prompts: list[str],
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        seed: int = 0,
        batch_size: int = 256,
    ) -> list[Generation]:
        """Generate one response per prompt. ``temperature=0`` is greedy decoding.

        Stopping on strings: ``mlx_lm`` can stop on token sequences, but a
        string like "</answer>" can be tokenised several ways depending on the
        text before it. So after every step we decode the last few tokens of
        each sequence and remove the sequence from the batch once a stop
        string appears. The returned text is cut just after the first stop
        string, like vLLM with ``include_stop_str_in_output=True``.
        """
        stop = stop or []
        prompt_ids = [self.tokenizer.encode(p) for p in prompts]
        # The Mac's GPU memory is shared with other processes, and Metal
        # reports "Insufficient Memory" when it runs short instead of
        # swapping. Then we free MLX's cache, wait, and retry with a smaller
        # batch. The result does not depend on the batch size for greedy
        # decoding; sampled outputs are still reproducible from the seed.
        for attempt in range(6):
            try:
                return self._generate_once(prompt_ids, max_tokens, temperature, top_p, stop, seed, batch_size)
            except RuntimeError as e:
                if "Insufficient Memory" not in str(e) or attempt == 5:
                    raise
                mx.clear_cache()
                batch_size = max(16, batch_size // 2)
                print(f"[MLXGenerator] Metal out of memory; retrying with batch size {batch_size}", flush=True)
                time.sleep(20)
        raise AssertionError("unreachable")

    def _generate_once(self, prompt_ids, max_tokens, temperature, top_p, stop, seed, batch_size):
        mx.random.seed(seed)
        sampler = make_sampler(temp=temperature, top_p=top_p if top_p < 1.0 else 0.0)
        # Enough tokens to contain any stop string plus a partial token on each side.
        tail = max((len(self.tokenizer.encode(s)) for s in stop), default=0) + 4

        gen = BatchGenerator(
            self.model,
            max_tokens=max_tokens,
            stop_tokens=[[t] for t in self.eos_token_ids],
            sampler=sampler,
            completion_batch_size=batch_size,
            prefill_batch_size=min(batch_size, 64),
        )
        try:
            uids = gen.insert(prompt_ids, [max_tokens] * len(prompt_ids))
            tokens = {uid: [] for uid in uids}
            reason = {}
            while responses := gen.next_generated():
                finished_by_text = []
                for r in responses:
                    if r.finish_reason == "stop":  # an EOS token; don't keep it
                        reason[r.uid] = "eos"
                        continue
                    tokens[r.uid].append(r.token)
                    if stop and any(s in self.tokenizer.decode(tokens[r.uid][-tail:]) for s in stop):
                        reason[r.uid] = "stop"
                        if r.finish_reason is None:
                            finished_by_text.append(r.uid)
                    elif r.finish_reason == "length":
                        reason[r.uid] = "length"
                if finished_by_text:
                    gen.remove(finished_by_text)
        finally:
            gen.close()
            mx.clear_cache()

        out = []
        for uid in uids:
            text = self.tokenizer.decode(tokens[uid])
            cut = min((text.find(s) + len(s) for s in stop if s in text), default=None)
            if cut is not None:
                text = text[:cut]
            out.append(Generation(text=text, num_tokens=len(tokens[uid]), finish_reason=reason.get(uid, "length")))
        return out

    def logits(self, prompt: str) -> np.ndarray:
        """Next-token logits at every position of ``prompt`` (float32), for tests."""
        ids = mx.array([self.tokenizer.encode(prompt)])
        return np.array(self.model(ids)[0].astype(mx.float32))
