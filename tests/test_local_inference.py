import json

import pytest

from translate_local import encode_input, load_specification
from translation_template import sha256


def test_adapter_template_and_base_revision_are_checked(tmp_path):
    template = "saved training template\n"
    spec = {"base_model": "google/translategemma-4b-it", "revision": "abc123",
            "template": {"extended_sha256": sha256(template)}}
    config = {"base_model_name_or_path": spec["base_model"], "revision": spec["revision"]}
    (tmp_path / "translation_prompt.json").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text(template, encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").touch()
    assert load_specification(tmp_path)[1] == spec
    config["revision"] = "different-checkpoint"
    (tmp_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="revisión"):
        load_specification(tmp_path)
    (tmp_path / "chat_template.jinja").write_text(template + "modified", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_specification(tmp_path)


def test_local_input_preserves_context_and_rejects_control_tokens():
    class IDs:
        shape = (1, 100)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"][0]["target_lang_code"] == "pu"
            return "prompt"

        def __call__(self, prompt, **kwargs):
            assert kwargs == {"add_special_tokens": False, "return_tensors": "pt"}
            return {"input_ids": IDs()}

    spec = {"template": {"language_code": "pu"}, "max_seq_length": 200}
    assert encode_input(Tokenizer(), spec, "es-pu", "Perro", 100)["input_ids"].shape == (1, 100)
    with pytest.raises(ValueError, match="contexto"):
        encode_input(Tokenizer(), spec, "es-pu", "Perro", 101)
    for text in ("<end_of_turn>", " "):
        with pytest.raises(ValueError):
            encode_input(Tokenizer(), spec, "es-pu", text, 50)
    with pytest.raises(ValueError, match="límite"):
        encode_input(Tokenizer(), spec, "es-pu", "Perro", 0)
