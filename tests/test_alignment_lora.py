import pytest
import torch

from alignment.lora import apply_lora, lora_state_dict, merged_state_dict

transformers = pytest.importorskip("transformers")


def _tiny():
    cfg = transformers.Qwen2Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return cfg, transformers.Qwen2ForCausalLM(cfg).eval()


def test_lora_starts_as_identity_and_only_adapters_train():
    cfg, model = _tiny()
    ids = torch.randint(0, 50, (2, 7))
    before = model(ids).logits
    params = apply_lora(model, rank=4, alpha=8)
    torch.testing.assert_close(model(ids).logits, before)  # B = 0 at init
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len(params) == 2 * 7 * cfg.num_hidden_layers


def test_merged_weights_reproduce_lora_model():
    cfg, model = _tiny()
    apply_lora(model, rank=4, alpha=8)
    with torch.no_grad():
        for k, v in lora_state_dict(model).items():
            v.copy_(torch.randn_like(v) * 0.1)
    ids = torch.randint(0, 50, (2, 7))
    expected = model(ids).logits
    dense = transformers.Qwen2ForCausalLM(cfg).eval()
    sd = merged_state_dict(model)
    assert set(sd) == set(dense.state_dict())  # plain HF names, no adapter keys
    dense.load_state_dict(sd)
    torch.testing.assert_close(dense(ids).logits, expected, rtol=1e-4, atol=1e-5)
