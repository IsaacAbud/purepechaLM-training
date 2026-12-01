"""Train a bidirectional QLoRA adapter; monitor the final 10% after every epoch."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import shutil

from data import (PROMPT_VERSION, digest, examples, read_jsonl,
                  split_train_test, tokenize_example, score_predictions, write_json, write_jsonl)
from translation_template import install_template, load_template
from progress import PeriodicProgress, trainer_progress_callback
from evaluation import epoch_trainer_class, recovery_callback


def language_lora_targets(model, target_modules):
    """Name text modules exactly; a regex avoids Unsloth's full-matrix redirect."""
    modules = dict(model.named_modules())
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    embedding_name = next(name for name, module in modules.items() if module is embedding)
    language_prefix = embedding_name.rsplit(".", 1)[0] + "."
    names = [name for name, module in modules.items()
             if name.rsplit(".", 1)[-1] in target_modules
             and (name.startswith(language_prefix) or module is head)]
    missing = set(target_modules) - {name.rsplit(".", 1)[-1] for name in names}
    if missing:
        raise ValueError(f"Módulos LoRA de lenguaje ausentes: {sorted(missing)}")
    return "(?:" + "|".join(re.escape(name) for name in names) + ")"


def enable_endpoint_lora(model):
    """Unsloth's training preparation can freeze PEFT's embedding A/B matrices."""
    for module in (model.get_input_embeddings(), model.get_output_embeddings()):
        parameters = [(name, param) for name, param in module.named_parameters()
                      if name.startswith(("lora_A.", "lora_B.", "lora_embedding_A.", "lora_embedding_B."))]
        if len(parameters) < 2:
            raise RuntimeError("Faltan adaptadores LoRA en embed_tokens o lm_head.")
        for _, parameter in parameters:
            parameter.requires_grad_(True)
    if any(parameter.requires_grad and ".lora_" not in name
           for name, parameter in model.named_parameters()):
        raise RuntimeError("Se esperaba entrenar solo parámetros LoRA, sin matrices base completas.")


def quantization_metadata(config):
    """Copy quantization settings to JSON, retaining dtype names and native scalars."""
    import torch

    def encode_dtype(value):
        if isinstance(value, torch.dtype):
            return str(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    settings = config.to_dict() if hasattr(config, "to_dict") else config
    return json.loads(json.dumps(settings, default=encode_dtype, allow_nan=False))


def run(config_path):
    # Unsloth must be imported BEFORE transformers, peft and trl.
    from unsloth import FastModel
    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, TrainerCallback, set_seed
    from transformers.trainer_callback import PrinterCallback, ProgressCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    progress = PeriodicProgress(float(os.environ.get("PROGRESS_EVERY_SECONDS", "60")))
    from datasets.utils.logging import disable_progress_bar
    disable_progress_bar()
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
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_identity = {"config_sha256": digest(cfg), "strategy": "ordered_90_10_holdout",
                    "worker_sha256": digest(Path(__file__).read_text(encoding="utf-8")),
                    "data_code_sha256": digest(Path(__file__).with_name("data.py").read_text(encoding="utf-8"))}
    identity_path = run_dir / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != run_identity:
            raise ValueError("El código o la configuración cambiaron. Usa otro experimento.")
    else:
        write_json(identity_path, run_identity)
    if (run_dir / "metrics.json").exists():
        print("Entrenamiento y test ya completados; se conservan.", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Se necesita una GPU CUDA; en Colab selecciona T4.")
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Falta el secreto HF_TOKEN. No lo escribas en una celda.")
    set_seed(cfg["seed"])
    train_rows, test_rows = split_train_test(rows)
    if cfg["smoke_test"]:
        train_rows, test_rows = train_rows[:16], test_rows[:4]
    write_json(run_dir / "split.json", {
        "train_row_indices": [r["row_index"] for r in train_rows],
        "test_row_indices": [r["row_index"] for r in test_rows],
        "train_pairs": len(train_rows), "test_pairs": len(test_rows),
        "train_directional_examples": 2 * len(train_rows),
        "test_directional_examples": 2 * len(test_rows),
    })

    # Exact Google checkpoint, quantized on load; one fresh adapter for this experiment.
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
        target_modules=language_lora_targets(model, cfg["lora_target_modules"]),
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        bias="none", random_state=cfg["seed"],
        use_gradient_checkpointing="unsloth",
    )
    enable_endpoint_lora(model)
    for peft_config in model.peft_config.values():
        peft_config.revision = cfg["model_revision"]
    model.config.use_cache = False
    model.print_trainable_parameters()
    train_examples = list(examples(train_rows, tokenizer, language_code))
    test_examples = list(examples(test_rows, tokenizer, language_code))
    train_tokens = [tokenize_example(e, tokenizer, cfg["max_seq_length"])
                    for e in progress.track(train_examples, "Tokenización train")]
    eval_tokens = [tokenize_example(e, tokenizer, cfg["max_seq_length"])
                   for e in progress.track(test_examples, "Tokenización evaluación")]
    for example in progress.track(test_examples, "Comprobación de contexto test"):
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
    environment_path = run_dir / "environment.json"
    environment = {"packages": versions, "python": sys.version,
                   "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                   "force_float32": os.environ.get("UNSLOTH_FORCE_FLOAT32", "0"),
                   "quantization": quantization}
    if environment_path.exists():
        previous = json.loads(environment_path.read_text(encoding="utf-8"))
        if previous["packages"] != versions:
            raise ValueError("Cambió el entorno de un entrenamiento incompleto. Restaura sus versiones o usa otra carpeta.")
    write_json(environment_path, environment)
    if not (run_dir / "requirements-freeze.txt").exists():
        frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (run_dir / "requirements-freeze.txt").write_text(frozen, encoding="utf-8")

    # Unsloth handles Gemma 3's special T4 precision path. Do not force BF16 on a T4.
    native_bf16 = torch.cuda.is_bf16_supported()
    force_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    def save_adapter(directory):
        # Vocabulary and frozen base embeddings are unchanged; retain only LoRA weights.
        model.save_pretrained(str(directory), save_embedding_layers=False)
        processor.save_pretrained(str(directory))
        tokenizer.save_pretrained(str(directory))
        (directory / "chat_template.jinja").write_text(template, encoding="utf-8")
        write_json(directory / "template_metadata.json", template_metadata)
        write_json(directory / "translation_prompt.json", {
            "version": PROMPT_VERSION, "example_es_pu": train_examples[0]["prompt"],
            "usage": "Use the saved chat_template.jinja with structured translation messages and apply_chat_template.",
            "template": template_metadata, "base_model": cfg["model_id"], "revision": cfg["model_revision"],
            "max_seq_length": cfg["max_seq_length"], "max_new_tokens": cfg["max_new_tokens"],
        })
        for filename in ("data.py", "translation_template.py", "translate.py"):
            (directory / filename).write_text(Path(__file__).with_name(filename).read_text(encoding="utf-8"), encoding="utf-8")

    args = SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        per_device_train_batch_size=1, gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["epochs"],
        max_steps=2 if cfg["smoke_test"] else -1,
        learning_rate=cfg["learning_rate"], warmup_ratio=0.05,
        weight_decay=0.01, lr_scheduler_type="linear", optim=cfg["optimizer"],
        seed=cfg["seed"], data_seed=cfg["seed"],
        bf16=native_bf16 and not force_float32,
        fp16=not native_bf16 and not force_float32,
        logging_steps=1 if cfg["smoke_test"] else 10, logging_nan_inf_filter=False,
        eval_strategy=cfg["evaluation_strategy"], per_device_eval_batch_size=1,
        prediction_loss_only=True, eval_accumulation_steps=1,
        disable_tqdm=True, save_strategy="steps", save_steps=cfg["save_steps"],
        save_total_limit=2, save_only_model=False, load_best_model_at_end=False,
        max_length=cfg["max_seq_length"], packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False, dataloader_num_workers=0,
        report_to="none", push_to_hub=False,
    )
    EpochTrainer = epoch_trainer_class(SFTTrainer, FastModel)
    trainer = EpochTrainer(
        model=model, processing_class=tokenizer, args=args,
        train_dataset=Dataset.from_list(train_tokens),
        eval_dataset=Dataset.from_list(eval_tokens),
        epoch_rows=test_rows, epoch_examples=test_examples, epoch_root=run_dir / "epochs",
        epoch_progress=progress, experiment_identity=run_identity,
        generation_limit=cfg["max_new_tokens"], save_adapter=save_adapter,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True,
                                           label_pad_token_id=-100, pad_to_multiple_of=8),
        callbacks=[trainer_progress_callback(TrainerCallback, progress)],
    )
    # Keep embedding LoRA trainable after any Trainer initialization hooks, too.
    enable_endpoint_lora(model)
    trainer.add_callback(recovery_callback(TrainerCallback, trainer))
    # disable_tqdm selects PrinterCallback in Transformers; remove both output callbacks.
    # The timed callback is the only source of routine Trainer output.
    trainer.remove_callback(PrinterCallback)
    trainer.remove_callback(ProgressCallback)
    # Confirm that the trainer preserved prompt masking and response labels.
    first = trainer.train_dataset[0]
    if list(first["labels"]) != train_tokens[0]["labels"]:
        raise RuntimeError("El entrenador modificó la máscara de respuestas.")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    stats = trainer.train(resume_from_checkpoint=checkpoint)
    adapter_dir = run_dir / "adapter"
    save_adapter(adapter_dir)
    # Save terminal training state so an interruption during generation need not retrain an epoch.
    trainer.save_state()
    terminal_checkpoint = checkpoint_dir / f"checkpoint-{trainer.state.global_step}"
    if not terminal_checkpoint.exists():
        trainer._save_checkpoint(trainer.model, trial=None)

    # Reuse the final epoch's full evaluation instead of translating it twice.
    epoch_paths = sorted((run_dir / "epochs").glob("epoch-*/metrics.json"))
    epoch_metrics = [json.loads(path.read_text(encoding="utf-8")) for path in epoch_paths]
    expected_epochs = 1 if cfg["smoke_test"] else cfg["epochs"]
    if len(epoch_metrics) != expected_epochs or epoch_metrics[-1]["identity"]["global_step"] != trainer.state.global_step:
        raise ValueError("Faltan evaluaciones completas de alguna época.")
    final_epoch_dir = epoch_paths[-1].parent
    predictions = read_jsonl(final_epoch_dir / "predictions.jsonl")
    scores = score_predictions(test_rows, predictions)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    shutil.copyfile(final_epoch_dir / "predictions.partial.jsonl", run_dir / "predictions.partial.jsonl")
    write_json(run_dir / "epoch_metrics.json", epoch_metrics)
    # This marker is written last. A failed or interrupted run is never counted as complete.
    metrics = {"strategy": "ordered_90_10_holdout", "smoke_test": cfg["smoke_test"], "directions": scores,
               "train": stats.metrics,
               "elapsed_seconds_this_process": time.monotonic() - started,
               "peak_gpu_gb": torch.cuda.max_memory_reserved() / 1024**3,
               "identity": run_identity, "evaluation_role": "development",
               "epochs": epoch_metrics}
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    cli = parser.parse_args()
    run(cli.config)
