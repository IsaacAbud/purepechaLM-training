"""Consecutive, equal-sized pair-level folds preserving the input file order."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

DIRECTIONS = ("es-pu", "pu-es")
PROMPT_VERSION = "translategemma-official-purepecha-v3"
CONTROL_TOKENS = ("<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def read_progress(path):
    """Recover a final interrupted JSONL write; reject corruption before the tail."""
    path = Path(path)
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    result = []
    for index, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if index != len(raw_lines) - 1 or line.endswith(b"\n"):
                raise ValueError("Predicciones parciales corruptas antes del final.") from None
            # Last line was interrupted before its terminating newline. Regenerate it.
    write_jsonl(path, result)
    return result


def normalize(text):
    """Only for auditing. Training text is preserved verbatim."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def nested(row, key):
    for part in key.split("."):
        row = row[part]
    return row


def audit_duplicates(rows):
    audit = {}
    for name, key in [("pair", lambda r: (normalize(r["es"]), normalize(r["pu"]))),
                      ("spanish", lambda r: normalize(r["es"])),
                      ("purepecha", lambda r: normalize(r["pu"]))]:
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        repeated = [g for g in groups.values() if len(g) > 1]
        crossed = [g for g in repeated if len({r["fold"] for r in g}) > 1]
        audit[name] = {
            "redundant_rows": sum(len(g) - 1 for g in repeated),
            "groups_spanning_folds": len(crossed),
            "rows_in_cross_fold_groups": sum(map(len, crossed)),
            "example_row_indices": [[r["row_index"] for r in g] for g in crossed[:10]],
        }
    return audit


def prepare(input_path, output_dir, n_folds=5,
            es_key="translation.es", pu_key="translation.pu"):
    """Preserve every row in order; consecutive blocks, remainder distributed first."""
    if n_folds < 2:
        raise ValueError("Se requieren al menos dos folds.")
    input_path, output_dir = Path(input_path), Path(output_dir)
    original = read_jsonl(input_path)
    if len(original) < n_folds:
        raise ValueError("Hay menos pares que folds.")
    rows = []
    for index, record in enumerate(original):
        try:
            es, pu = nested(record, es_key), nested(record, pu_key)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Fila {index + 1}: se esperaban {es_key} y {pu_key}.") from exc
        if any(not isinstance(t, str) or not t.strip() for t in (es, pu)):
            raise ValueError(f"Fila {index + 1}: traducción vacía o no textual.")
        if any(token in text for token in CONTROL_TOKENS for text in (es, pu)):
            raise ValueError(f"Fila {index + 1}: contiene tokens de control del modelo.")
        rows.append({"row_index": index, "pair_id": record.get("pair_id", f"row_{index:06d}"),
                     "es": es, "pu": pu})
    base, remainder = divmod(len(rows), n_folds)
    start = 0
    for fold in range(n_folds):
        end = start + base + (fold < remainder)
        for index in range(start, end):
            rows[index]["fold"] = fold
        start = end
    manifest = {
        "schema_version": 2, "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "n_folds": n_folds, "n_pairs": len(rows),
        "es_key": es_key, "pu_key": pu_key,
        "split_method": "consecutive_equal_size_by_row_no_shuffle_no_stratification_no_deduplication",
        "pairs_sha256": digest(rows),
        "fold_sizes": [sum(r["fold"] == f for r in rows) for f in range(n_folds)],
        "duplicates": audit_duplicates(rows),
    }
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Los datos o la división cambiaron. Usa otro directorio de experimento.")
    write_jsonl(output_dir / "pairs.jsonl", rows)
    write_json(manifest_path, manifest)
    return rows, manifest


def split_fold(rows, fold):
    train = [r for r in rows if r["fold"] != fold]
    validation = [r for r in rows if r["fold"] == fold]
    if not train or not validation:
        raise ValueError(f"Fold {fold}: train o validation vacío.")
    assert not ({r["row_index"] for r in train} & {r["row_index"] for r in validation})
    return train, validation


def translation_messages(text, direction, language_code="pu", answer=None):
    if direction not in DIRECTIONS:
        raise ValueError(direction)
    source, target = ("es", language_code) if direction == "es-pu" else (language_code, "es")
    messages = [{"role": "user", "content": [{"type": "text", "source_lang_code": source,
                                             "target_lang_code": target, "text": text}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def prompt_for(text, direction, tokenizer, language_code="pu"):
    return tokenizer.apply_chat_template(translation_messages(text, direction, language_code),
                                         tokenize=False, add_generation_prompt=True)


def examples(rows, tokenizer=None, language_code="pu"):
    for row in rows:
        for direction in DIRECTIONS:
            source, target = (row["es"], row["pu"]) if direction == "es-pu" else (row["pu"], row["es"])
            example = {"row_index": row["row_index"], "pair_id": row["pair_id"],
                       "direction": direction, "source": source, "reference": target}
            if tokenizer is not None:
                prompt = prompt_for(source, direction, tokenizer, language_code)
                full = tokenizer.apply_chat_template(translation_messages(source, direction, language_code, target),
                                                      tokenize=False, add_generation_prompt=False)
                if not full.startswith(prompt):
                    raise ValueError("La conversación completa no conserva el prefijo de inferencia.")
                example.update(prompt=prompt, completion=full[len(prompt):])
            yield example


def tokenize_example(example, tokenizer, max_length):
    # Tokenize the exact full rendering once. A token may join the header's newline
    # to the first answer character, so lengths of separately encoded strings are unsafe.
    encoded = tokenizer(example["prompt"] + example["completion"], add_special_tokens=False,
                        return_offsets_mapping=True)
    ids = encoded["input_ids"]
    boundary = len(example["prompt"])
    labels = [token if end > boundary else -100
              for token, (_, end) in zip(ids, encoded["offset_mapping"])]
    if len(ids) > max_length:
        raise ValueError(f"Fila {example['row_index']}, {example['direction']}: "
                         f"{len(ids)} tokens > {max_length}. No se trunca ni elimina el par.")
    if not any(label != -100 for label in labels):
        raise ValueError("Respuesta sin tokens.")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": labels}


def validate_predictions(rows, predictions):
    expected = {(r["row_index"], d) for r in rows for d in DIRECTIONS}
    actual = [(p["row_index"], p["direction"]) for p in predictions]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Predicciones duplicadas, faltantes o ajenas al fold.")
    return True


def summarize(experiment_dir):
    """Only aggregate a full set of out-of-fold translations, never partial runs."""
    from sacrebleu.metrics import BLEU, CHRF
    root = Path(experiment_dir)
    rows = read_jsonl(root / "data" / "pairs.jsonl")
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    if digest(rows) != manifest["pairs_sha256"]:
        raise ValueError("Los pares preparados no coinciden con su manifiesto.")
    fold_metrics, all_predictions = [], []
    for fold in range(manifest["n_folds"]):
        fold_dir = root / f"fold_{fold}"
        metrics = json.loads((fold_dir / "metrics.json").read_text(encoding="utf-8"))
        if metrics["smoke_test"]:
            raise ValueError("Una prueba corta no es una evaluación completa.")
        predictions = read_jsonl(fold_dir / "predictions.jsonl")
        validate_predictions([r for r in rows if r["fold"] == fold], predictions)
        fold_metrics.append(metrics)
        all_predictions.extend(predictions)
    validate_predictions(rows, all_predictions)
    import statistics
    summary = {"n_folds": manifest["n_folds"], "n_pairs": len(rows),
               "duplicates": manifest["duplicates"], "directions": {}}
    for direction in DIRECTIONS:
        subset = [p for p in all_predictions if p["direction"] == direction]
        hypotheses, references = [p["prediction"] for p in subset], [[p["reference"] for p in subset]]
        chrf, bleu = CHRF(word_order=2), BLEU(tokenize="13a")
        result = {"n": len(subset), "oof_chrf_pp": chrf.corpus_score(hypotheses, references).score,
                  "oof_bleu": bleu.corpus_score(hypotheses, references).score,
                  "chrf_signature": str(chrf.get_signature()), "bleu_signature": str(bleu.get_signature())}
        for metric in ("chrf_pp", "bleu"):
            scores = [m["directions"][direction][metric] for m in fold_metrics]
            result[metric + "_mean"] = statistics.mean(scores)
            result[metric + "_std_sample"] = statistics.stdev(scores)
        summary["directions"][direction] = result
    write_json(root / "summary.json", summary)
    write_jsonl(root / "oof_predictions.jsonl", all_predictions)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    _, report = prepare(args.input_path, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
