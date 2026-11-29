"""Extend the actual pinned Google template, changing only its language dictionary."""
import ast
import hashlib
import json
from pathlib import Path
import re

from cv_data import write_json

LANGUAGE_NAME = "Purépecha"
TEMPLATE_VERSION = "translategemma-official-purepecha-v3"
LANGUAGES = re.compile(r"({%-?\s*set\s+languages\s*=\s*)(\{.*?\})(\s*-?%})", re.DOTALL)


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extend_template(original):
    matches = list(LANGUAGES.finditer(original))
    if len(matches) != 1:
        raise ValueError("No se reconoce el diccionario de idiomas de la plantilla oficial. No se sustituye por otra plantilla.")
    match = matches[0]
    languages = ast.literal_eval(match.group(2))
    if not isinstance(languages, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                               for k, v in languages.items()):
        raise ValueError("El diccionario oficial no contiene códigos y nombres textuales.")
    # Never overwrite ANY existing language, even if the fallback is already present.
    code = next((candidate for candidate in ("pu", "x-purepecha") if candidate not in languages), None)
    if code is None:
        raise ValueError("Los identificadores pu y x-purepecha ya están ocupados en la plantilla oficial.")
    position = match.start(2) + 1
    insertion = "\n    " + json.dumps(code) + ": " + json.dumps(LANGUAGE_NAME, ensure_ascii=False) + ","
    extended = original[:position] + insertion + original[position:]
    return extended, {"version": TEMPLATE_VERSION, "language_code": code, "language_name": LANGUAGE_NAME,
                      "pu_already_used_by": languages.get("pu"), "original_language_count": len(languages),
                      "original_sha256": sha256(original), "extended_sha256": sha256(extended)}


def prepare_template(model_id, revision, output_dir):
    """Download ONLY from the original Google repository, using the runtime HF secret."""
    from huggingface_hub import HfApi, hf_hub_download
    filenames = HfApi().list_repo_files(model_id, revision=revision)
    if "chat_template.jinja" in filenames:
        filename = "chat_template.jinja"
        original = Path(hf_hub_download(model_id, filename, revision=revision)).read_text(encoding="utf-8")
    else:
        filename = next((f for f in ("chat_template.json", "tokenizer_config.json") if f in filenames), None)
        if filename is None:
            raise ValueError("El repositorio original no contiene una plantilla reconocida.")
        config = json.loads(Path(hf_hub_download(model_id, filename, revision=revision)).read_text(encoding="utf-8"))
        original = config.get("chat_template")
    if not isinstance(original, str) or not original.strip():
        raise ValueError("La plantilla oficial no es una cadena Jinja única.")
    extended, metadata = extend_template(original)
    metadata.update(model_id=model_id, model_revision=revision, source_file=filename)
    output_dir = Path(output_dir)
    if (output_dir / "metadata.json").exists():
        if json.loads((output_dir / "metadata.json").read_text(encoding="utf-8")) != metadata:
            raise ValueError("Cambió la plantilla. Usa otro experimento.")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "original.jinja").write_text(original, encoding="utf-8")
    (output_dir / "chat_template.jinja").write_text(extended, encoding="utf-8")
    write_json(output_dir / "metadata.json", metadata)
    return metadata


def load_template(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
    if metadata["version"] != TEMPLATE_VERSION or sha256(template) != metadata["extended_sha256"]:
        raise ValueError("La plantilla guardada no coincide con su versión o hash.")
    return template, metadata


def install_template(processor, template):
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.chat_template = template
    if processor is not tokenizer:
        processor.chat_template = template
    return tokenizer
