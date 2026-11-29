import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cv_data import (DIRECTIONS, examples, prepare, prompt_for, split_fold,
                     tokenize_example, validate_predictions, write_jsonl)


def dataset(tmp_path, n=23):
    rows = [{"pair_id": f"pair_{i}", "group_id": "same_source",
             "translation": {"es": f"español {i}", "pu": f"purépecha {i}"}} for i in range(n)]
    path = tmp_path / "master.jsonl"
    write_jsonl(path, rows)
    return path, rows


def test_symmetric_reproducible_split_preserves_every_row_and_text(tmp_path):
    path, original = dataset(tmp_path)
    rows, manifest = prepare(path, tmp_path / "first")
    again, second = prepare(path, tmp_path / "second")
    assert rows == again and manifest == second
    assert manifest["fold_sizes"] == [5, 5, 5, 4, 4]
    assert len(rows) == len(original)
    for record, before in zip(rows, original):
        assert record["es"] == before["translation"]["es"]
        assert record["pu"] == before["translation"]["pu"]
    seen = []
    start = 0
    for fold in range(5):
        train, val = split_fold(rows, fold)
        end = start + manifest["fold_sizes"][fold]
        assert [r["row_index"] for r in val] == list(range(start, end))
        start = end
        assert len(train) + len(val) == len(original)
        assert {r["row_index"] for r in train}.isdisjoint(r["row_index"] for r in val)
        seen.extend(r["row_index"] for r in val)
        assert len(list(examples(train))) == 2 * len(train)
    assert sorted(seen) == list(range(len(rows)))
    assert "no_shuffle" in manifest["split_method"]
    assert "seed" not in manifest


def test_duplicate_rows_are_preserved_and_reported_not_grouped(tmp_path):
    path, original = dataset(tmp_path, 10)
    for record in original:
        record["translation"] = {"es": " Sí  come ", "pu": "Ácha"}
    write_jsonl(path, original)
    rows, manifest = prepare(path, tmp_path / "split")
    assert len(rows) == 10
    assert manifest["fold_sizes"] == [2] * 5
    assert manifest["duplicates"]["pair"]["redundant_rows"] == 9
    assert manifest["duplicates"]["pair"]["groups_spanning_folds"] == 1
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


def test_full_oof_aggregation_and_partial_run_rejection(tmp_path):
    pytest.importorskip("sacrebleu")
    from cv_data import summarize, write_json
    path, original = dataset(tmp_path, 25)
    rows, _ = prepare(path, tmp_path / "run" / "data")
    for fold in range(5):
        _, val = split_fold(rows, fold)
        predictions = [dict(row_index=e["row_index"], direction=e["direction"],
                            reference=e["reference"], prediction=e["reference"]) for e in examples(val)]
        write_jsonl(tmp_path / "run" / f"fold_{fold}" / "predictions.jsonl", predictions)
        write_json(tmp_path / "run" / f"fold_{fold}" / "metrics.json", {
            "smoke_test": False,
            "directions": {d: {"bleu": 100., "chrf_pp": 100.} for d in DIRECTIONS},
        })
    result = summarize(tmp_path / "run")
    for direction in DIRECTIONS:
        assert result["directions"][direction]["n"] == len(original)
        assert result["directions"][direction]["oof_chrf_pp"] == pytest.approx(100.)
        assert result["directions"][direction]["chrf_pp_std_sample"] == 0.
    write_json(tmp_path / "run" / "fold_0" / "metrics.json", {"smoke_test": True})
    with pytest.raises(ValueError, match="prueba corta"):
        summarize(tmp_path / "run")


def test_prediction_progress_recovers_only_an_interrupted_tail(tmp_path):
    from cv_data import read_progress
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
    for name in ("cv_data.py", "cv_template.py", "train_fold.py", "translate.py"):
        assert embedded[name] == (root / "scripts" / name).read_text(encoding="utf-8")
