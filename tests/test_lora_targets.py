"""Exercise endpoint LoRA gradients and adapter round trips with a tiny Gemma 3."""
import copy
import re

import pytest

from train import enable_endpoint_lora, language_lora_targets


def test_gemma_endpoint_adapters_train_and_reload_without_base_weights(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    from safetensors.torch import load_file

    torch.manual_seed(34)
    config = Gemma3TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, max_position_embeddings=32,
                             sliding_window=16, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                             tie_word_embeddings=False)
    base = Gemma3ForCausalLM(config)
    # A visual projection with the same leaf name must never receive an adapter.
    base.vision_tower = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(16, 16)})
    original = copy.deepcopy(base.state_dict())
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
               "down_proj", "lm_head", "embed_tokens"]
    pattern = language_lora_targets(base, targets)
    assert not re.fullmatch(pattern, "vision_tower.q_proj")
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8,
                                                    target_modules=pattern, task_type="CAUSAL_LM"))
    # Reproduce Unsloth freezing the embedding's LoRA matrices during preparation.
    for parameter in model.get_input_embeddings().parameters():
        parameter.requires_grad_(False)
    enable_endpoint_lora(model)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert all(".lora_" in name for name in trainable)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if name in trainable}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    tokens = torch.tensor([[1, 4, 5, 6, 2]])
    model(input_ids=tokens, labels=tokens).loss.backward()
    for endpoint in (model.get_input_embeddings(), model.get_output_embeddings()):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in endpoint.parameters())
    optimizer.step()
    for endpoint in ("embed_tokens", "lm_head"):
        assert any(endpoint in name and not torch.equal(before[name], parameter)
                   for name, parameter in model.named_parameters() if name in before)
    model.save_pretrained(tmp_path, save_embedding_layers=False)
    saved = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert all(".lora_" in name for name in saved)
    model.eval()
    expected = model(input_ids=tokens).logits.detach()
    fresh = Gemma3ForCausalLM(config)
    fresh.vision_tower = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(16, 16)})
    fresh.load_state_dict(original)
    restored = peft.PeftModel.from_pretrained(fresh, tmp_path).eval()
    torch.testing.assert_close(restored(input_ids=tokens).logits, expected)


def test_target_selection_rejects_missing_modules():
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 4)
            self.lm_head = torch.nn.Linear(4, 8)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    with pytest.raises(ValueError, match="q_proj"):
        language_lora_targets(Model(), ["q_proj"])
