"""Resumable epoch evaluation with bounded logging and preserved training RNG."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random

from data import read_jsonl, read_progress, score_predictions, write_json, write_jsonl


@contextmanager
def preserve_random_state():
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def translate_evaluation(model, tokenizer, rows, rendered_examples, directory,
                         max_new_tokens, progress, phase):
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    partial_path = directory / "predictions.partial.jsonl"
    predictions = read_progress(partial_path)
    expected = {(e["row_index"], e["direction"]): e for e in rendered_examples}
    completed = set()
    for prediction in predictions:
        key = (prediction["row_index"], prediction["direction"])
        example = expected.get(key)
        if example is None or key in completed or any(prediction[k] != example[k]
                                                     for k in ("pair_id", "source", "reference")):
            raise ValueError("Predicciones parciales de evaluación incompatibles o duplicadas.")
        completed.add(key)
    eos_ids = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")} - {None})
    device = model.get_input_embeddings().weight.device
    progress.update(phase, len(completed), len(expected), force=True)
    with partial_path.open("a", encoding="utf-8") as stream:
        for example in rendered_examples:
            if (example["row_index"], example["direction"]) in completed:
                continue
            inputs = tokenizer(example["prompt"], add_special_tokens=False, return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                           use_cache=True, eos_token_id=eos_ids,
                                           pad_token_id=tokenizer.pad_token_id)
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            prediction = {k: example[k] for k in ("row_index", "pair_id", "direction", "source", "reference")}
            prediction.update(split="development", prediction=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                              generated_tokens=len(tokens),
                              hit_token_limit=len(tokens) == max_new_tokens and int(tokens[-1]) not in eos_ids)
            predictions.append(prediction)
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            stream.flush()
            progress.update(phase, len(predictions), len(expected))
    scores = score_predictions(rows, predictions)
    write_jsonl(directory / "predictions.jsonl", predictions)
    progress.update(phase, len(predictions), len(expected), force=True)
    return scores


def epoch_trainer_class(trainer_base, fast_model):
    """Use Trainer's epoch scheduling for loss; add translations and snapshots."""
    class EpochTrainer(trainer_base):
        def __init__(self, *args, epoch_rows, epoch_examples, epoch_root, epoch_progress,
                     experiment_identity, generation_limit, save_adapter, **kwargs):
            super().__init__(*args, **kwargs)
            self.epoch_rows, self.epoch_examples = epoch_rows, epoch_examples
            self.epoch_root, self.epoch_progress = Path(epoch_root), epoch_progress
            self.experiment_identity, self.generation_limit = experiment_identity, generation_limit
            self.save_adapter = save_adapter

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            epoch = float(self.state.epoch or 0)
            step = self.state.global_step
            directory = self.epoch_root / f"epoch-{math.ceil(epoch):03d}-step-{step:06d}"
            identity = dict(experiment=self.experiment_identity, epoch=epoch, global_step=step)
            identity_path, metrics_path = directory / "identity.json", directory / "metrics.json"
            if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("La evaluación pertenece a otro checkpoint o experimento.")
            write_json(identity_path, identity)
            if metrics_path.exists():
                saved = json.loads(metrics_path.read_text(encoding="utf-8"))
                if saved["identity"] != identity or score_predictions(self.epoch_rows, read_jsonl(directory / "predictions.jsonl")) != saved["directions"]:
                    raise ValueError("La evaluación guardada no coincide con sus predicciones.")
                self.log(saved["trainer_metrics"])
                return saved["trainer_metrics"]

            # A disconnect during generation must resume these exact weights,
            # optimizer and RNG, rather than recomputing the end of the epoch.
            self._save_checkpoint(self.model, trial=None)
            self.control.should_save = False
            self.save_adapter(directory / "adapter")
            was_training = self.model.training
            cache = self.model.config.use_cache
            padding_side = self.processing_class.padding_side
            with preserve_random_state():
                try:
                    metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
                    fast_model.for_inference(self.model)
                    self.model.config.use_cache = True
                    self.model.eval()
                    directions = translate_evaluation(
                        self.model, self.processing_class, self.epoch_rows, self.epoch_examples,
                        directory, self.generation_limit, self.epoch_progress,
                        f"Traducción evaluación época {epoch:g}")
                finally:
                    fast_model.for_training(self.model, use_gradient_checkpointing="unsloth")
                    self.model.config.use_cache = cache
                    self.processing_class.padding_side = padding_side
                    self.model.train(was_training)
            if not math.isfinite(metrics[metric_key_prefix + "_loss"]):
                raise FloatingPointError("Pérdida de evaluación no finita.")
            for direction, scores in directions.items():
                for name in ("bleu", "chrf_pp", "hit_token_limit"):
                    metrics[f"{metric_key_prefix}_{direction.replace('-', '_')}_{name}"] = scores[name]
            self.log(metrics)
            write_json(metrics_path, {"identity": identity, "evaluation_role": "development",
                                      "directions": directions, "trainer_metrics": metrics})
            print(f"Evaluación época {epoch:g}: " + json.dumps(metrics, ensure_ascii=False), flush=True)
            return metrics

    return EpochTrainer


def recovery_callback(callback_base, trainer):
    class RecoverEpoch(callback_base):
        def on_train_begin(self, args, state, control, **kwargs):
            # Trainer restores model/state before this event, including when the
            # terminal checkpoint has already completed all optimization steps.
            epoch = state.epoch or 0
            if state.global_step and epoch > 0 and math.isclose(epoch, round(epoch), abs_tol=1e-8):
                trainer.evaluate()
            return control
    return RecoverEpoch()
