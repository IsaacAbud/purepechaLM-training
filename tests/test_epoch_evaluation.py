"""Exercise actual generation recovery, training state restoration and epoch scheduling."""
import json
from pathlib import Path
import random

import pytest

from data import examples, read_jsonl
from evaluation import (epoch_trainer_class, preserve_random_state, recovery_callback,
                        translate_evaluation)
from progress import PeriodicProgress, trainer_progress_callback


@pytest.mark.parametrize("fails", [False, True])
def test_evaluation_preserves_python_numpy_and_torch_random_states(fails):
    torch = pytest.importorskip("torch")
    import numpy as np
    random.seed(37)
    np.random.seed(37)
    torch.manual_seed(37)
    expected = (random.random(), np.random.random(), torch.rand(1))
    random.seed(37)
    np.random.seed(37)
    torch.manual_seed(37)
    try:
        with preserve_random_state():
            random.random(), np.random.random(), torch.rand(10)
            if fails:
                raise RuntimeError("interrupted evaluation")
    except RuntimeError:
        pass
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    assert torch.equal(torch.rand(1), expected[2])


def test_partial_translations_resume_without_repeating_or_mixing_examples(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import BatchEncoding

    class Tokenizer:
        eos_token_id, pad_token_id = 1, 0

        def convert_tokens_to_ids(self, token):
            return 1

        def __call__(self, text, **kwargs):
            return BatchEncoding({"input_ids": torch.tensor([[2]])})

        def decode(self, tokens, **kwargs):
            return "translation"

    class Model:
        calls, interrupt = 0, True

        def get_input_embeddings(self):
            return torch.nn.Embedding(8, 4)

        def generate(self, **kwargs):
            self.calls += 1
            if self.interrupt and self.calls == 2:
                raise RuntimeError("disconnect")
            return torch.tensor([[2, 3, 1]])

    rows = [{"row_index": 9, "pair_id": "p", "es": "hola", "pu": "pua"}]
    rendered = [dict(e, prompt=e["source"]) for e in examples(rows)]
    model, tokenizer = Model(), Tokenizer()
    progress = PeriodicProgress(60, emit=lambda line: None)
    with pytest.raises(RuntimeError, match="disconnect"):
        translate_evaluation(model, tokenizer, rows, rendered, tmp_path, 8, progress, "epoch 1")
    assert len(read_jsonl(tmp_path / "predictions.partial.jsonl")) == 1
    model.interrupt = False
    scores = translate_evaluation(model, tokenizer, rows, rendered, tmp_path, 8, progress, "epoch 1")
    assert model.calls == 3
    assert all(scores[d]["n"] == 1 for d in scores)
    assert len(read_jsonl(tmp_path / "predictions.jsonl")) == 2
    # A different checkpoint's input cannot reuse these cached translations.
    rendered[0]["source"] = "another input"
    with pytest.raises(ValueError, match="incompatibles"):
        translate_evaluation(model, tokenizer, rows, rendered, tmp_path, 8, progress, "epoch 1")


def test_real_trainer_recovers_an_interrupted_epoch_before_continuing(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast,
                              Trainer, TrainerCallback, TrainingArguments, default_data_collator)
    from transformers.trainer_callback import PrinterCallback

    torch.set_num_threads(1)
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "hola": 3, "pua": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]")
    # The extended production template uses <end_of_turn>; use the same stop ID here.
    tokenizer.add_special_tokens({"additional_special_tokens": ["<end_of_turn>"]})
    rows = [{"row_index": 9, "pair_id": "p", "es": "hola", "pu": "pua"}]
    rendered = [dict(e, prompt=e["source"]) for e in examples(rows)]
    tokens = [{"input_ids": [3, 4, 1], "attention_mask": [1, 1, 1], "labels": [-100, 4, 1]}] * 2
    lines = []

    class FastModel:
        @staticmethod
        def for_inference(model):
            model.eval()

        @staticmethod
        def for_training(model, use_gradient_checkpointing):
            model.train()

    EpochTrainer = epoch_trainer_class(Trainer, FastModel)
    counts = {"generate": 0, "interrupt": True}

    def make_trainer():
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_embd=8, n_layer=1, n_head=1,
                                          n_positions=16, bos_token_id=1, eos_token_id=1, pad_token_id=0))
        original_generate = model.generate

        def generate(*args, **kwargs):
            counts["generate"] += 1
            if counts["interrupt"] and counts["generate"] == 2:
                raise RuntimeError("synthetic Colab disconnect")
            return original_generate(*args, **kwargs)

        model.generate = generate
        args = TrainingArguments(output_dir=str(tmp_path / "checkpoints"), use_cpu=True,
                                 num_train_epochs=4, per_device_train_batch_size=1, per_device_eval_batch_size=1,
                                 eval_strategy="epoch", save_strategy="steps", save_steps=100, save_total_limit=2,
                                 prediction_loss_only=True, disable_tqdm=True, report_to="none", logging_steps=1)
        progress = PeriodicProgress(3600, emit=lines.append)

        def save_adapter(directory):
            model.save_pretrained(directory)
            tokenizer.save_pretrained(directory)

        trainer = EpochTrainer(model=model, args=args, processing_class=tokenizer,
                               train_dataset=tokens, eval_dataset=tokens, data_collator=default_data_collator,
                               epoch_rows=rows, epoch_examples=rendered, epoch_root=tmp_path / "epochs",
                               epoch_progress=progress, experiment_identity={"run": "tiny-offline"},
                               generation_limit=1, save_adapter=save_adapter,
                               callbacks=[trainer_progress_callback(TrainerCallback, progress)])
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(recovery_callback(TrainerCallback, trainer))
        return trainer

    interrupted = make_trainer()
    with pytest.raises(RuntimeError, match="Colab disconnect"):
        interrupted.train()
    assert interrupted.model.training and interrupted.model.config.use_cache
    checkpoint = tmp_path / "checkpoints/checkpoint-2"
    assert checkpoint.is_dir()
    first_dir = tmp_path / "epochs/epoch-001-step-000002"
    assert len(read_jsonl(first_dir / "predictions.partial.jsonl")) == 1
    assert not (first_dir / "metrics.json").exists()
    from safetensors.torch import load_file
    epoch_one_weights = load_file(str(checkpoint / "model.safetensors"))

    counts["interrupt"] = False
    resumed = make_trainer()
    resumed.train(resume_from_checkpoint=str(checkpoint))
    metrics_paths = sorted((tmp_path / "epochs").glob("*/metrics.json"))
    metrics = [json.loads(p.read_text()) for p in metrics_paths]
    assert [m["identity"]["epoch"] for m in metrics] == [1, 2, 3, 4]
    assert counts["generate"] == 9  # first success + failed call + recovery + epochs 2–4
    assert resumed.state.global_step == 8
    assert resumed.model.training
    assert not torch.equal(epoch_one_weights["transformer.h.0.attn.c_attn.weight"],
                           resumed.model.state_dict()["transformer.h.0.attn.c_attn.weight"])
    assert all(len(read_jsonl(p.parent / "predictions.jsonl")) == 2 for p in metrics_paths)
    assert all("eval_loss" in m["trainer_metrics"] for m in metrics)
    assert all((p.parent / "adapter/model.safetensors").is_file() for p in metrics_paths)
    # Epoch 3 survives checkpoint rotation and differs from the final epoch's weights.
    third = load_file(str(metrics_paths[2].parent / "adapter/model.safetensors"))
    fourth = load_file(str(metrics_paths[3].parent / "adapter/model.safetensors"))
    assert not torch.equal(third["transformer.h.0.attn.c_attn.weight"],
                           fourth["transformer.h.0.attn.c_attn.weight"])
    assert len(list((tmp_path / "checkpoints").glob("checkpoint-*"))) == 2
    # Start/end per phase only; no output per training/evaluation example.
    assert len(lines) < 45

    # A completed terminal checkpoint reuses its evaluation without generation.
    completed = make_trainer()
    completed.train(resume_from_checkpoint=str(tmp_path / "checkpoints/checkpoint-8"))
    assert counts["generate"] == 9
