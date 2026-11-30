"""Inference using the saved extended official TranslateGemma template."""
import argparse
import json
from pathlib import Path

from data import prompt_for
from translation_template import install_template, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", help="Path to the completed run's adapter directory")
    parser.add_argument("direction", choices=["es-pu", "pu-es"])
    parser.add_argument("text")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args()
    from unsloth import FastModel
    import torch
    from peft import PeftModel
    adapter_path = Path(args.adapter)
    specification = json.loads((adapter_path / "translation_prompt.json").read_text(encoding="utf-8"))
    context = specification["max_seq_length"]
    max_new_tokens = args.max_new_tokens or specification["max_new_tokens"]
    model, processor = FastModel.from_pretrained(
        model_name=specification["base_model"], revision=specification["revision"],
        use_exact_model_name=True, max_seq_length=context, load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    tokenizer = getattr(processor, "tokenizer", processor)
    template = (adapter_path / "chat_template.jinja").read_text(encoding="utf-8")
    if sha256(template) != specification["template"]["extended_sha256"]:
        raise ValueError("La plantilla del adaptador cambió.")
    tokenizer = install_template(processor, template)
    FastModel.for_inference(model)
    inputs = tokenizer(prompt_for(args.text, args.direction, tokenizer,
                                   specification["template"]["language_code"]), add_special_tokens=False,
                       return_tensors="pt").to("cuda")
    if inputs["input_ids"].shape[1] + max_new_tokens > context:
        raise ValueError("El prompt más la generación supera el contexto del entrenamiento.")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                eos_token_id=list({tokenizer.eos_token_id,
                                                   tokenizer.convert_tokens_to_ids("<end_of_turn>")} - {None}),
                                pad_token_id=tokenizer.pad_token_id)
    print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
