"""Checks for the MLX sampler and the torch -> MLX weight sync.

These load Qwen2.5-0.5B, so they are skipped when the model is not in the
local Hugging Face cache or MLX is not installed.
"""

import numpy as np
import pytest
import torch

mlx = pytest.importorskip("mlx.core")
transformers = pytest.importorskip("transformers")

MODEL = "Qwen/Qwen2.5-0.5B"


@pytest.fixture(scope="module")
def setup():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True)
    except Exception:
        pytest.skip(f"{MODEL} not cached")
    from alignment.generation import MLXGenerator

    gen = MLXGenerator(MODEL, tok)
    return tok, model.eval(), gen


PROMPT = "Question: Tom has 3 apples and buys 5 more. How many apples does he have?\nAnswer:"


def _torch_logits(model, tok, prompt):
    ids = torch.tensor([tok.encode(prompt)])
    with torch.no_grad():
        return model(ids).logits[0].float().numpy()


def test_weight_sync_makes_mlx_match_torch(setup):
    tok, model, gen = setup
    # Perturb the torch model so that a missing sync would be detected.
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * p.std() * torch.randn_like(p))
    ref = _torch_logits(model, tok, PROMPT)
    stale = gen.logits(PROMPT)
    gen.load_torch_weights(model)
    synced = gen.logits(PROMPT)

    err_stale = np.abs(stale - ref).max()
    err_synced = np.abs(synced - ref).max()
    # bf16 weights and activations give errors of order 0.1-1 logit out of a range of ~30.
    assert err_synced < 0.25 * err_stale
    # The predicted next token agrees at nearly every position.
    agree = (synced.argmax(-1) == ref.argmax(-1)).mean()
    assert agree >= 0.9
    # Log-softmax over the vocab agrees closely where it matters (the top token).
    def logsm(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    top = ref.argmax(-1)
    rows = np.arange(len(top))
    assert np.abs(logsm(synced)[rows, top] - logsm(ref)[rows, top]).max() < 0.5


def test_greedy_generation_and_stop_strings(setup):
    tok, _, gen = setup
    # A fresh copy: the fixture's model was perturbed by the test above.
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).eval()
    gen.load_torch_weights(model)
    outs = gen.generate([PROMPT, PROMPT], max_tokens=40, temperature=0.0, stop=["\n"])
    # Greedy decoding is deterministic across identical prompts in one batch.
    assert outs[0].text == outs[1].text
    # Text is cut right after the first stop string.
    assert outs[0].text.count("\n") <= 1 and (outs[0].finish_reason != "stop" or outs[0].text.endswith("\n"))
    # Torch greedy agrees on the first tokens (bf16 vs fp32 can diverge later on near-ties).
    ids = torch.tensor([tok.encode(PROMPT)])
    with torch.no_grad():
        hf = model.generate(ids, max_new_tokens=8, do_sample=False)
    hf_text = tok.decode(hf[0, ids.shape[1]:])
    n = min(len(hf_text), len(outs[0].text), 12)
    assert hf_text[:n] == outs[0].text[:n]


def test_sampling_is_seeded(setup):
    tok, model, gen = setup
    a = gen.generate([PROMPT] * 4, max_tokens=16, temperature=1.0, seed=123)
    b = gen.generate([PROMPT] * 4, max_tokens=16, temperature=1.0, seed=123)
    assert [g.text for g in a] == [g.text for g in b]
    # Different samples within a batch (with temperature 1 these almost surely differ).
    assert len({g.text for g in a}) > 1
