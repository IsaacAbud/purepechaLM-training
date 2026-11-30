import json

import pytest

from conftest import ORIGINAL, TemplateTokenizer
from data import examples, tokenize_example, translation_messages, write_json
from translation_template import (LANGUAGES, LANGUAGE_NAME, extend_template, install_template,
                         load_template, sha256)


def test_existing_languages_render_identically_and_only_dictionary_is_extended():
    extended, metadata = extend_template(ORIGINAL)
    assert metadata["language_code"] == "pu" and metadata["pu_already_used_by"] is None
    dictionary = LANGUAGES.search(extended).group(2)
    assert '"pu": "Purépecha"' in dictionary
    insertion = '\n    "pu": "Purépecha",'
    assert extended.replace(insertion, "", 1) == ORIGINAL
    original_tokenizer, new_tokenizer = TemplateTokenizer(ORIGINAL), TemplateTokenizer(extended)
    for source, target in (("es", "en"), ("en", "es")):
        messages = [{"role": "user", "content": [{"type": "text", "source_lang_code": source,
                                                 "target_lang_code": target, "text": "Texto áéí"}]}]
        for generation in (False, True):
            old = original_tokenizer.apply_chat_template(messages, add_generation_prompt=generation)
            new = new_tokenizer.apply_chat_template(messages, add_generation_prompt=generation)
            assert old == new
            assert original_tokenizer.encode(old) == new_tokenizer.encode(new)


def test_code_collision_uses_fallback_without_overwriting_existing_language():
    occupied = ORIGINAL.replace('"es": "Spanish"', '"pu": "Existing language", "es": "Spanish"')
    extended, metadata = extend_template(occupied)
    assert metadata["language_code"] == "x-purepecha"
    assert metadata["pu_already_used_by"] == "Existing language"
    assert '"pu": "Existing language"' in extended
    assert '"x-purepecha": "Purépecha"' in extended
    both = occupied.replace('"en": "English"', '"en": "English", "x-purepecha": "Other language"')
    with pytest.raises(ValueError, match="ocupados"):
        extend_template(both)


def test_unknown_template_shape_is_rejected():
    with pytest.raises(ValueError, match="diccionario"):
        extend_template("An unrelated generic Gemma chat template")


def test_both_directions_use_same_template_and_mask_only_prompt(template_tokenizer):
    row = {"row_index": 0, "pair_id": "a", "es": "Buenos días", "pu": "Ná eránts'ki"}
    for example in examples([row], template_tokenizer):
        assert LANGUAGE_NAME in example["prompt"]
        assert "(pu)" in example["prompt"]
        expected = template_tokenizer.apply_chat_template(
            translation_messages(example["source"], example["direction"], answer=example["reference"]))
        assert example["prompt"] + example["completion"] == expected
        tokens = tokenize_example(example, template_tokenizer, 2048)
        boundary = len(template_tokenizer.encode(example["prompt"]))
        assert tokens["labels"][:boundary] == [-100] * boundary
        assert tokens["labels"][boundary:] == tokens["input_ids"][boundary:]


def test_saved_template_reload_and_hash_check(tmp_path, template_tokenizer):
    extended, metadata = extend_template(ORIGINAL)
    (tmp_path / "chat_template.jinja").write_text(extended, encoding="utf-8")
    write_json(tmp_path / "metadata.json", metadata)
    reloaded, info = load_template(tmp_path)
    assert info == metadata
    class Processor:
        tokenizer = TemplateTokenizer(ORIGINAL)
    processor = Processor()
    tokenizer = install_template(processor, reloaded)
    assert tokenizer.chat_template == processor.chat_template == extended
    assert tokenizer.apply_chat_template(translation_messages("Hola", "es-pu")) == \
        template_tokenizer.apply_chat_template(translation_messages("Hola", "es-pu"))
    (tmp_path / "chat_template.jinja").write_text(extended + "changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_template(tmp_path)


def test_answer_token_spanning_header_newline_is_not_lost():
    class MergingTokenizer:
        def __call__(self, text, **kwargs):
            assert text == "P\nA"
            return {"input_ids": [1, 2], "offset_mapping": [(0, 1), (1, 3)]}
    encoded = tokenize_example({"prompt": "P\n", "completion": "A", "row_index": 0,
                                "direction": "es-pu"}, MergingTokenizer(), 2048)
    assert encoded["input_ids"] == [1, 2]  # Exact full tokenization is retained.
    assert encoded["labels"] == [-100, 2]


def test_transformers_tokenizer_save_and_reload(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    backend = Tokenizer(WordLevel({"[UNK]": 0, "<bos>": 1}, unk_token="[UNK]"))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", bos_token="<bos>")
    template, metadata = extend_template(ORIGINAL)
    install_template(tokenizer, template)
    tokenizer.save_pretrained(tmp_path)
    restored = transformers.AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)
    assert restored.chat_template == template
    for direction in ("es-pu", "pu-es"):
        messages = translation_messages("Hola", direction, metadata["language_code"])
        assert tokenizer.apply_chat_template(messages) == restored.apply_chat_template(messages)
