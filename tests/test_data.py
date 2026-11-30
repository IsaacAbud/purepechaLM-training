import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from data import (DIRECTIONS, examples, prepare, prompt_for, split_train_test,
                     tokenize_example, validate_predictions, write_jsonl)


def dataset(tmp_path, n=23):
    rows = [{"pair_id": f"pair_{i}", "group_id": "same_source",
             "translation": {"es": f"frase de prueba español {i}", "pu": f"frase de prueba purépecha {i}"}} for i in range(n)]
    path = tmp_path / "master.jsonl"
    write_jsonl(path, rows)
    return path, rows


@pytest.mark.parametrize("n", [2, 10, 23, 7193])
def test_ordered_90_10_split_preserves_every_row_and_text(tmp_path, n):
    from data import read_jsonl
    path, original = dataset(tmp_path, n)
    rows, manifest = prepare(path, tmp_path / "first")
    again, second = prepare(path, tmp_path / "second")
    assert rows == again and manifest == second
    boundary = 9 * n // 10
    assert manifest["train_pairs"] == boundary
    assert manifest["test_pairs"] == n - boundary
    assert len(rows) == len(original)
    for record, before in zip(rows, original):
        assert record["es"] == before["translation"]["es"]
        assert record["pu"] == before["translation"]["pu"]
    train, test = split_train_test(rows)
    assert [r["row_index"] for r in train] == list(range(boundary))
    assert [r["row_index"] for r in test] == list(range(boundary, n))
    assert {r["row_index"] for r in train}.isdisjoint(r["row_index"] for r in test)
    assert len(list(examples(train))) == 2 * boundary
    assert len(list(examples(test))) == 2 * (n - boundary)
    assert read_jsonl(tmp_path / "first" / "train.jsonl") == train
    assert read_jsonl(tmp_path / "first" / "test.jsonl") == test
    assert "no_shuffle" in manifest["split_method"]
    assert "seed" not in manifest


def test_duplicate_rows_are_preserved_and_reported_not_grouped(tmp_path):
    path, original = dataset(tmp_path, 10)
    for record in original:
        record["translation"] = {"es": " Sí  come ", "pu": "Ácha"}
    write_jsonl(path, original)
    rows, manifest = prepare(path, tmp_path / "split")
    assert len(rows) == 10
    assert manifest["train_pairs"] == 9 and manifest["test_pairs"] == 1
    assert manifest["duplicates"]["pair"]["redundant_rows"] == 9
    assert manifest["duplicates"]["pair"]["groups_spanning_train_test"] == 1
    assert rows[0]["es"] == " Sí  come "


def test_source_metadata_never_changes_assignment(tmp_path):
    path, original = dataset(tmp_path)
    before, _ = prepare(path, tmp_path / "first")
    for i, record in enumerate(original):
        record["group_id"] = f"source_{i % 10}"
    write_jsonl(path, original)
    after, _ = prepare(path, tmp_path / "second")
    assert before == after


def test_directions_and_control_tokens(template_tokenizer):
    row = {"row_index": 0, "pair_id": "a", "es": "Buenos días", "pu": "Ná eránts'ki"}
    forward, reverse = list(examples([row], template_tokenizer))
    assert forward["direction"] == "es-pu" and forward["reference"] == row["pu"]
    assert reverse["direction"] == "pu-es" and reverse["reference"] == row["es"]
    assert forward["prompt"].startswith("<bos><start_of_turn>user\n")
    assert forward["prompt"].endswith("<start_of_turn>model\n")
    assert forward["prompt"].count(row["es"]) == 1
    assert forward["completion"] == row["pu"] + "<end_of_turn>\n"
    assert forward["prompt"] != reverse["prompt"]
    with pytest.raises(ValueError):
        prompt_for("hola", "unsupported", template_tokenizer)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text, add_special_tokens),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_prompt_is_masked_response_is_supervised_and_overlength_stops():
    example = {"row_index": 4, "direction": "pu-es", "prompt": "PROMPT", "completion": "ANSWER"}
    record = tokenize_example(example, CharacterTokenizer(), 12)
    assert record["labels"][:6] == [-100] * 6
    assert record["labels"][6:] == record["input_ids"][6:]
    assert len(record["attention_mask"]) == len(record["labels"]) == 12
    with pytest.raises(ValueError, match="No se trunca"):
        tokenize_example(example, CharacterTokenizer(), 11)


def test_changed_dataset_cannot_overwrite_experiment(tmp_path):
    path, original = dataset(tmp_path)
    prepare(path, tmp_path / "split")
    prepare(path, tmp_path / "split")
    old_manifest = (tmp_path / "split" / "manifest.json").read_text(encoding="utf-8")
    original[0]["translation"]["es"] = "Texto modificado"
    write_jsonl(path, original)
    with pytest.raises(ValueError, match="cambiaron"):
        prepare(path, tmp_path / "split")
    assert (tmp_path / "split" / "manifest.json").read_text(encoding="utf-8") == old_manifest


@pytest.mark.parametrize("bad", [None, "", "  ", 17, "<end_of_turn>"])
def test_invalid_translation_fails_before_training(tmp_path, bad):
    path, original = dataset(tmp_path)
    original[3]["translation"]["pu"] = bad
    write_jsonl(path, original)
    with pytest.raises(ValueError, match="Fila 4"):
        prepare(path, tmp_path / "split")


def test_prediction_coverage_rejects_missing_duplicate_or_wrong_direction(tmp_path):
    path, _ = dataset(tmp_path)
    rows, _ = prepare(path, tmp_path / "split")
    predictions = [{"row_index": r["row_index"], "direction": d} for r in rows for d in DIRECTIONS]
    assert validate_predictions(rows, predictions)
    for invalid in (predictions[:-1], predictions + predictions[:1],
                    predictions[:-1] + [{"row_index": 999, "direction": "es-pu"}]):
        with pytest.raises(ValueError):
            validate_predictions(rows, invalid)


def test_complete_test_scoring_and_partial_or_smoke_rejection(tmp_path):
    pytest.importorskip("sacrebleu")
    from data import summarize, score_predictions, write_json
    path, _ = dataset(tmp_path, 50)
    root = tmp_path / "run"
    rows, _ = prepare(path, root / "data")
    train, test = split_train_test(rows)
    predictions = [dict(row_index=e["row_index"], direction=e["direction"],
                        reference=e["reference"], prediction=e["reference"]) for e in examples(test)]
    metrics = {"smoke_test": False, "directions": score_predictions(test, predictions)}
    write_jsonl(root / "run" / "predictions.jsonl", predictions)
    write_json(root / "run" / "metrics.json", metrics)
    result = summarize(root)
    assert result["n_training_runs"] == 1
    for direction in DIRECTIONS:
        assert result["directions"][direction]["n"] == len(test)
        assert result["directions"][direction]["chrf_pp"] == pytest.approx(100.)
        assert result["directions"][direction]["bleu"] == pytest.approx(100.)
        assert "nw:2" in result["directions"][direction]["chrf_signature"]
    with pytest.raises(ValueError):
        score_predictions(test, predictions[:-1])
    with pytest.raises(ValueError):
        score_predictions(test, predictions + predictions[:1])
    with pytest.raises(ValueError):
        score_predictions(test, predictions + [dict(predictions[0], row_index=train[0]["row_index"])])
    wrong = [dict(p) for p in predictions]
    wrong[0]["reference"] = "referencia incorrecta"
    with pytest.raises(ValueError, match="referencia"):
        score_predictions(test, wrong)
    write_jsonl(root / "run" / "predictions.jsonl", predictions[:-1])
    with pytest.raises(ValueError):
        summarize(root)
    write_json(root / "run" / "metrics.json", {"smoke_test": True})
    with pytest.raises(ValueError, match="prueba corta"):
        summarize(root)


def test_prediction_progress_recovers_only_an_interrupted_tail(tmp_path):
    from data import read_progress
    path = tmp_path / "partial.jsonl"
    path.write_bytes(b'{"row": 0}\n{"row": ')
    assert read_progress(path) == [{"row": 0}]
    assert path.read_bytes().endswith(b"\n")
    path.write_bytes(b'{"row": 0}')
    assert read_progress(path) == [{"row": 0}]
    assert path.read_bytes().endswith(b"\n")
    path.write_bytes(b'{"row":\n{"row": 1}\n')
    with pytest.raises(ValueError, match="corruptas"):
        read_progress(path)


def test_notebook_embeds_exact_scripts_and_has_no_execution_outputs():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "nb" / "Gemma3_(4B).ipynb").read_text(encoding="utf-8"))
    embedded = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            first, body = source.split("\n", 1)
            embedded[first.rsplit("/", 1)[1]] = body
            compile(body, first, "exec")
        else:
            compile(source, "notebook-cell", "exec")
    for name in ("data.py", "translation_template.py", "progress.py", "evaluation.py", "train.py", "translate.py"):
        assert embedded[name] == (root / "scripts" / name).read_text(encoding="utf-8")
