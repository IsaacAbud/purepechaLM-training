"""Run ONE independent bidirectional QLoRA fold in a fresh Colab process."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from cv_data import (DIRECTIONS, PROMPT_VERSION, digest, examples, read_jsonl, read_progress,
                     split_fold, tokenize_example, validate_predictions, write_json, write_jsonl)
from cv_template import install_template, load_template


def quantization_metadata(config):
    """Copy quantization settings to JSON, retaining dtype names and native scalars."""
    import torch

    def encode_dtype(value):
        if isinstance(value, torch.dtype):
            return str(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    settings = config.to_dict() if hasattr(config, "to_dict") else config
    return json.loads(json.dumps(settings, default=encode_dtype, allow_nan=False))


def run(config_path, fold):
    # Unsloth must be imported BEFORE transformers, peft and trl.
    from unsloth import FastModel
    import torch
    from datasets import Dataset
    from sacrebleu.metrics import BLEU, CHRF
    from transformers import DataCollatorForSeq2Seq, TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parent
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    rows = read_jsonl(root / "data" / "pairs.jsonl")
    if digest(rows) != manifest["pairs_sha256"] or cfg["data_manifest_sha256"] != digest(manifest):
        raise ValueError("Los datos cambiaron después de configurar el experimento.")
    if cfg["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Cambió el prompt: usa un nuevo experimento.")
    for filename, expected_hash in cfg["code_sha256"].items():
        if digest(Path(__file__).with_name(filename).read_text(encoding="utf-8")) != expected_hash:
            raise ValueError("Cambió el código del experimento. Usa otra carpeta.")
    if not 0 <= fold < manifest["n_folds"]:
        raise ValueError("Fold fuera de rango.")
    fold_dir = root / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    run_identity = {"config_sha256": digest(cfg), "fold": fold,
                    "worker_sha256": digest(Path(__file__).read_text(encoding="utf-8")),
                    "data_code_sha256": digest(Path(__file__).with_name("cv_data.py").read_text(encoding="utf-8"))}
    identity_path = fold_dir / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != run_identity:
            raise ValueError("El código o la configuración cambiaron. Usa otro experimento.")
    else:
        write_json(identity_path, run_identity)
    if (fold_dir / "metrics.json").exists():
        print(f"Fold {fold} ya completado; se conserva.", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Se necesita una GPU CUDA; en Colab selecciona T4.")
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Falta el secreto HF_TOKEN. No lo escribas en una celda.")
    set_seed(cfg["seed"])
    train_rows, val_rows = split_fold(rows, fold)
    if cfg["smoke_test"]:
        train_rows, val_rows = train_rows[:16], val_rows[:4]
    write_json(fold_dir / "split.json", {
        "train_row_indices": [r["row_index"] for r in train_rows],
        "validation_row_indices": [r["row_index"] for r in val_rows],
        "train_pairs": len(train_rows), "validation_pairs": len(val_rows),
        "train_directional_examples": 2 * len(train_rows),
        "validation_directional_examples": 2 * len(val_rows),
    })

    # Exact Google checkpoint, quantized on load. Never reuse another fold's adapter.
    model, processor = FastModel.from_pretrained(
        model_name=cfg["model_id"], revision=cfg["model_revision"],
        use_exact_model_name=True, max_seq_length=cfg["max_seq_length"],
        load_in_4bit=True, load_in_8bit=False, full_finetuning=False,
        dtype=None, token=os.environ["HF_TOKEN"],
        use_gradient_checkpointing="unsloth",
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    template, template_metadata = load_template(root / "template")
    if template_metadata != cfg["template"]:
        raise ValueError("La plantilla no coincide con la configuración del experimento.")
    tokenizer = install_template(processor, template)
    language_code = template_metadata["language_code"]
    for token in ("<bos>", "<start_of_turn>", "<end_of_turn>"):
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        if len(token_ids) != 1 or token_ids[0] == tokenizer.unk_token_id:
            raise ValueError(f"Token de control desconocido: {token}")
    quantization = quantization_metadata(getattr(model.config, "quantization_config", {}))
    if not quantization.get("load_in_4bit", quantization.get("_load_in_4bit", False)):
        raise RuntimeError("El modelo no se cargó en 4 bits.")
    if quantization.get("bnb_4bit_quant_type") != "nf4" or not quantization.get("bnb_4bit_use_double_quant"):
        raise RuntimeError("Se esperaba NF4 con doble cuantización. Revisa la versión de Unsloth.")
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0,
        bias="none", random_state=cfg["seed"],
        use_gradient_checkpointing="unsloth",
    )
    for peft_config in model.peft_config.values():
        peft_config.revision = cfg["model_revision"]
    model.config.use_cache = False
    model.print_trainable_parameters()
    train_examples = list(examples(train_rows, tokenizer, language_code))
    val_examples = list(examples(val_rows, tokenizer, language_code))
    train_tokens = [tokenize_example(e, tokenizer, cfg["max_seq_length"]) for e in train_examples]
    val_tokens = [tokenize_example(e, tokenizer, cfg["max_seq_length"]) for e in val_examples]
    for example in val_examples:
        prompt_len = len(tokenizer.encode(example["prompt"], add_special_tokens=False))
        if prompt_len + cfg["max_new_tokens"] > cfg["max_seq_length"]:
            raise ValueError(f"Fila {example['row_index']}: prompt + max_new_tokens supera el contexto. "
                             "Ajusta las longitudes antes de entrenar.")
        if len(tokenizer.encode(example["completion"], add_special_tokens=False)) > cfg["max_new_tokens"]:
            raise ValueError(f"Fila {example['row_index']}: la referencia supera max_new_tokens.")

    versions = {name: importlib.metadata.version(name) for name in (
        "unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft", "datasets",
        "bitsandbytes", "accelerate", "sacrebleu")}
    # Match the environment used by the last checkpoint instead of silently resuming after upgrades.
    environment_path = fold_dir / "environment.json"
    environment = {"packages": versions, "python": sys.version,
                   "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                   "force_float32": os.environ.get("UNSLOTH_FORCE_FLOAT32", "0"),
                   "quantization": quantization}
    if environment_path.exists():
        previous = json.loads(environment_path.read_text(encoding="utf-8"))
        if previous["packages"] != versions:
            raise ValueError("Cambió el entorno de un fold incompleto. Restaura sus versiones o usa otra carpeta.")
    write_json(environment_path, environment)
    if not (fold_dir / "requirements-freeze.txt").exists():
        frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (fold_dir / "requirements-freeze.txt").write_text(frozen, encoding="utf-8")

    class FiniteMetrics(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for key, value in (logs or {}).items():
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise FloatingPointError(f"Métrica no finita: {key}={value}")

    # Unsloth handles Gemma 3's special T4 precision path. Do not force BF16 on a T4.
    native_bf16 = torch.cuda.is_bf16_supported()
    force_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    args = SFTConfig(
        output_dir=str(fold_dir / "checkpoints"),
        per_device_train_batch_size=1, gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        per_device_eval_batch_size=1, num_train_epochs=cfg["epochs"],
        max_steps=2 if cfg["smoke_test"] else -1,
        learning_rate=cfg["learning_rate"], warmup_ratio=0.05,
        weight_decay=0.01, lr_scheduler_type="linear", optim="adamw_8bit",
        seed=cfg["seed"], data_seed=cfg["seed"],
        bf16=native_bf16 and not force_float32,
        fp16=not native_bf16 and not force_float32,
        logging_steps=1 if cfg["smoke_test"] else 10, logging_nan_inf_filter=False,
        eval_strategy="epoch", save_strategy="steps", save_steps=cfg["save_steps"],
        save_total_limit=2, save_only_model=False, load_best_model_at_end=False,
        prediction_loss_only=True, eval_accumulation_steps=1,
        max_length=cfg["max_seq_length"], packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False, dataloader_num_workers=0,
        report_to="none", push_to_hub=False,
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, args=args,
        train_dataset=Dataset.from_list(train_tokens), eval_dataset=Dataset.from_list(val_tokens),
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True,
                                           label_pad_token_id=-100, pad_to_multiple_of=8),
        callbacks=[FiniteMetrics()],
    )
    # Confirm that the trainer preserved prompt masking and response labels.
    first = trainer.train_dataset[0]
    if list(first["labels"]) != train_tokens[0]["labels"]:
        raise RuntimeError("El entrenador modificó la máscara de respuestas.")
    checkpoint_dir = fold_dir / "checkpoints"
    checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    stats = trainer.train(resume_from_checkpoint=checkpoint)
    validation = trainer.evaluate()
    if not math.isfinite(validation["eval_loss"]):
        raise FloatingPointError("Validation loss no finita.")
    adapter_dir = fold_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    # Save the same extended template for AutoTokenizer / AutoProcessor and our inference CLI.
    tokenizer.save_pretrained(str(adapter_dir))
    (adapter_dir / "chat_template.jinja").write_text(template, encoding="utf-8")
    write_json(adapter_dir / "template_metadata.json", template_metadata)
    write_json(adapter_dir / "translation_prompt.json", {
        "version": PROMPT_VERSION, "example_es_pu": train_examples[0]["prompt"],
        "usage": "Use the saved chat_template.jinja with structured translation messages and apply_chat_template.",
        "template": template_metadata,
        "base_model": cfg["model_id"], "revision": cfg["model_revision"],
        "max_seq_length": cfg["max_seq_length"], "max_new_tokens": cfg["max_new_tokens"],
    })
    for filename in ("cv_data.py", "cv_template.py", "translate.py"):
        (adapter_dir / filename).write_text(Path(__file__).with_name(filename).read_text(encoding="utf-8"),
                                           encoding="utf-8")
    # Save terminal training state so an interruption during generation need not retrain an epoch.
    trainer.save_state()
    terminal_checkpoint = checkpoint_dir / f"checkpoint-{trainer.state.global_step}"
    if not terminal_checkpoint.exists():
        trainer._save_checkpoint(trainer.model, trial=None)

    FastModel.for_inference(model)
    model.config.use_cache = True
    model.eval()
    eos_ids = list({tokenizer.convert_tokens_to_ids("<end_of_turn>"), tokenizer.eos_token_id} - {None})
    partial_path = fold_dir / "predictions.partial.jsonl"
    predictions = read_progress(partial_path)
    expected = {(e["row_index"], e["direction"]): e for e in val_examples}
    completed = set()
    for prediction in predictions:
        key = (prediction["row_index"], prediction["direction"])
        if key not in expected or key in completed or prediction["reference"] != expected[key]["reference"]:
            raise ValueError("Predicciones parciales incompatibles o duplicadas.")
        completed.add(key)
    with partial_path.open("a", encoding="utf-8") as stream:
        for index, example in enumerate(val_examples):
            key = (example["row_index"], example["direction"])
            if key in completed:
                continue
            inputs = tokenizer(example["prompt"], add_special_tokens=False,
                               return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"],
                                           do_sample=False, use_cache=True,
                                           eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id)
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            prediction = {k: example[k] for k in ("row_index", "pair_id", "direction", "source", "reference")}
            prediction.update(fold=fold, prediction=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                              generated_tokens=len(tokens),
                              hit_token_limit=len(tokens) == cfg["max_new_tokens"] and int(tokens[-1]) not in eos_ids)
            predictions.append(prediction)
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            stream.flush()
            if (index + 1) % 50 == 0:
                print(f"Fold {fold}: {index + 1}/{len(val_examples)} traducciones", flush=True)
    validate_predictions(val_rows, predictions)
    scores = {}
    for direction in DIRECTIONS:
        subset = [p for p in predictions if p["direction"] == direction]
        hypotheses, references = [p["prediction"] for p in subset], [[p["reference"] for p in subset]]
        chrf, bleu = CHRF(word_order=2), BLEU(tokenize="13a")
        scores[direction] = {"n": len(subset), "chrf_pp": chrf.corpus_score(hypotheses, references).score,
                             "bleu": bleu.corpus_score(hypotheses, references).score,
                             "chrf_signature": str(chrf.get_signature()), "bleu_signature": str(bleu.get_signature()),
                             "hit_token_limit": sum(p["hit_token_limit"] for p in subset)}
    write_jsonl(fold_dir / "predictions.jsonl", predictions)
    # This marker is written last. A failed or interrupted fold is never counted as complete.
    metrics = {"fold": fold, "smoke_test": cfg["smoke_test"], "directions": scores,
               "eval_loss": validation["eval_loss"], "train": stats.metrics,
               "elapsed_seconds_this_process": time.monotonic() - started,
               "peak_gpu_gb": torch.cuda.max_memory_reserved() / 1024**3,
               "identity": run_identity}
    write_json(fold_dir / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    cli = parser.parse_args()
    run(cli.config, cli.fold)
