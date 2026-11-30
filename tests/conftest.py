"""Synthetic dictionary-based template fixture; production downloads Google's template."""
from pathlib import Path
import sys

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from translation_template import extend_template

ORIGINAL = '''{%- set languages = {"es": "Spanish", "en": "English"} -%}
{{ bos_token }}
{%- for message in messages -%}
{%- if message.role == 'user' -%}
{%- set content = message.content[0] -%}
{{ '<start_of_turn>user\nTranslate from ' + languages[content.source_lang_code] + ' (' + content.source_lang_code + ') to ' + languages[content.target_lang_code] + ' (' + content.target_lang_code + '):\n' + content.text }}
{%- else -%}
{{ '<start_of_turn>model\n' + message.content }}
{%- endif -%}
{{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}{{ '<start_of_turn>model\n' }}{%- endif -%}
'''


class TemplateTokenizer:
    def __init__(self, template):
        self.chat_template = template

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        return environment.from_string(self.chat_template).render(
            messages=messages, bos_token="<bos>", add_generation_prompt=add_generation_prompt)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text, add_special_tokens),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


@pytest.fixture
def template_tokenizer():
    return TemplateTokenizer(extend_template(ORIGINAL)[0])
