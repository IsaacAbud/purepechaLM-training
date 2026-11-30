"""Windows/Linux inference with Transformers + PEFT; no Unsloth required."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
import warnings

from data import CONTROL_TOKENS, DIRECTIONS, prompt_for, read_jsonl
from translation_template import sha256


def load_specification(adapter):
    adapter = Path(adapter).resolve()
    spec = json.loads((adapter / "translation_prompt.json").read_text(encoding="utf-8"))
    template = (adapter / "chat_template.jinja").read_text(encoding="utf-8")
    if sha256(template) != spec["template"]["extended_sha256"]:
        raise ValueError("La plantilla no coincide con el hash del entrenamiento.")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config["base_model_name_or_path"] != spec["base_model"] or config["revision"] != spec["revision"]:
        raise ValueError("El modelo base o su revisión no coinciden con el adaptador.")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Falta adapter_model.safetensors.")
    return adapter, spec, template


def encode_input(tokenizer, spec, direction, text, max_new_tokens):
    if not text.strip():
        raise ValueError("El texto está vacío.")
    if any(token in text for token in CONTROL_TOKENS):
        raise ValueError("El texto contiene tokens de control.")
    if not 1 <= max_new_tokens <= spec["max_seq_length"]:
        raise ValueError("El límite de generación debe estar entre 1 y el contexto guardado.")
    prompt = prompt_for(text, direction, tokenizer, spec["template"]["language_code"])
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    if inputs["input_ids"].shape[1] + max_new_tokens > spec["max_seq_length"]:
        raise ValueError("El texto más la generación supera el contexto de entrenamiento; no se trunca.")
    return inputs


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter")
    parser.add_argument("direction", choices=["es-pu", "pu-es"], nargs="?", default="es-pu")
    parser.add_argument("text", nargs="?")
    parser.add_argument("--interactive", action="store_true", help="Conserva el modelo cargado. /es-pu, /pu-es, /salir")
    parser.add_argument("--check", action="store_true", help="Comprueba adaptador, tokenizer, CUDA y acceso al modelo sin descargar pesos")
    parser.add_argument("--offline", action="store_true", help="Usa solo los pesos ya descargados")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--compare-base", action="store_true", help="Genera también con el adaptador desactivado")
    parser.add_argument("--output", type=Path, help="Añade las pruebas a un archivo JSONL")
    parser.add_argument("--test-file", type=Path, help="JSONL con direction, source y reference opcional; carga el modelo una sola vez")
    args = parser.parse_args()
    if not args.check and not args.interactive and args.text is None and not args.test_file:
        parser.error("Proporciona un texto o usa --interactive / --test-file.")

    adapter, spec, template = load_specification(args.adapter)
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration
    from peft import PeftModel
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError

    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, trust_remote_code=False)
    tokenizer.chat_template = template
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encode_input(tokenizer, spec, args.direction, args.text or "Perro", args.max_new_tokens)
    test_rows = read_jsonl(args.test_file) if args.test_file else []
    for row in test_rows:
        if row.get("direction") not in DIRECTIONS:
            raise ValueError("Dirección inválida en el archivo de pruebas.")
        encode_input(tokenizer, spec, row["direction"], row["source"], args.max_new_tokens)
    print(f"Base: {spec['base_model']} @ {spec['revision']}", flush=True)
    print(f"PyTorch {torch.__version__}; CUDA disponible: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB", flush=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Este Python no tiene PyTorch con CUDA. Instala la variante CUDA o usa --device cpu.")
    try:
        hf_hub_download(spec["base_model"], "config.json", revision=spec["revision"], local_files_only=args.offline)
    except GatedRepoError:
        raise SystemExit("Falta acceso al modelo base. Acepta su licencia en Hugging Face y ejecuta hf auth login en esta terminal; no compartas el token en el chat.")
    except LocalEntryNotFoundError:
        raise SystemExit("Falta el modelo base en caché o no hay conexión. La primera carga necesita descargar los pesos.")
    if args.check:
        from safetensors import safe_open
        with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
            print(f"Adaptador válido: {len(weights.keys())} tensores. Plantilla y tokenizer correctos. Acceso al modelo confirmado.")
        return

    kwargs = dict(revision=spec["revision"], local_files_only=args.offline,
                  low_cpu_mem_usage=True, attn_implementation="sdpa", trust_remote_code=False)
    if args.device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        # Text-only translation never calls the vision modules. Keep those frozen
        # modules on CPU so the language model and its KV cache fit a 4 GiB GPU.
        kwargs.update(dtype=dtype, device_map={"model.language_model": 0, "lm_head": 0,
                                                   "model.vision_tower": "cpu",
                                                   "model.multi_modal_projector": "cpu"},
                      quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=dtype,
                                                           llm_int8_enable_fp32_cpu_offload=True,
                                                           llm_int8_skip_modules=["lm_head", "vision_tower", "multi_modal_projector"]))
    else:
        kwargs.update(dtype=torch.float32, device_map={"": "cpu"})
        print("CPU sin cuantización: requiere bastante más RAM y será lento.", flush=True)
    print("Cargando el modelo base y el adaptador (la primera vez descarga los pesos)...", flush=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(spec["base_model"], **kwargs)
    # PEFT otherwise recalculates an automatic map after base weights already
    # occupy VRAM, which can move the entire language model back to CPU.
    peft_device_map = {"base_model.model." + name: device for name, device in kwargs["device_map"].items()}
    if args.device == "cpu":
        peft_device_map = {"": "cpu"}
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False, device_map=peft_device_map)
    model.eval()
    model.config.use_cache = True
    if args.device == "cuda":
        text_devices = {parameter.device.type for name, parameter in model.named_parameters() if ".language_model." in name}
        if text_devices != {"cuda"}:
            raise RuntimeError(f"El lenguaje no permanece completamente en CUDA: {text_devices}")
        print(f"Modelo cargado. VRAM reservada: {torch.cuda.memory_reserved() / 1024**3:.2f} GiB.", flush=True)
    device = model.get_input_embeddings().weight.device
    eos_ids = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")} - {None})

    def translate(text, direction, reference=None):
        inputs = encode_input(tokenizer, spec, direction, text, args.max_new_tokens).to(device)
        for label in (["base", "adapter"] if args.compare_base else ["adapter"]):
            started = time.perf_counter()
            with (model.disable_adapter() if label == "base" else nullcontext()), torch.inference_mode(), warnings.catch_warnings():
                # The first parameter belongs to the unused, offloaded vision
                # tower. GenerationMixin reports its meta device as the model
                # device even though text parameters and inputs are all CUDA.
                if args.device == "cuda":
                    warnings.filterwarnings("ignore", message=r"You are calling \.generate\(\).*whereas the model is on meta\.",
                                            category=UserWarning, module=r"transformers\.generation\.utils")
                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                        top_k=None, top_p=None, use_cache=True,
                                        eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id)
            tokens = output[0, inputs["input_ids"].shape[1]:]
            result = dict(direction=direction, source=text, model=label,
                          prediction=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                          generated_tokens=len(tokens), seconds=round(time.perf_counter() - started, 3),
                          hit_token_limit=len(tokens) == args.max_new_tokens and int(tokens[-1]) not in eos_ids,
                          base_model=spec["base_model"], revision=spec["revision"],
                          max_new_tokens=args.max_new_tokens, device=args.device,
                          torch_dtype=str(kwargs["dtype"]),
                          quantization="nf4_double" if args.device == "cuda" else "none")
            if args.device == "cuda":
                result["peak_gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
            if reference is not None:
                result["reference"] = reference
            print(f"[{label}] {result['prediction']}", flush=True)
            print(f"  {len(tokens)} tokens; {result['seconds']} s" + ("; LÍMITE ALCANZADO" if result["hit_token_limit"] else ""), flush=True)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    if args.text:
        translate(args.text, args.direction)
    for row in test_rows:
        translate(row["source"], row["direction"], row.get("reference"))
    if args.interactive:
        direction = args.direction
        print("Escribe /es-pu o /pu-es para cambiar dirección; /salir para terminar.")
        while True:
            try:
                text = input(f"{direction}> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text == "/salir":
                break
            if text in ("/es-pu", "/pu-es"):
                direction = text[1:]
                continue
            if text:
                try:
                    translate(text, direction)
                except ValueError as error:
                    print(error)


if __name__ == "__main__":
    main()
