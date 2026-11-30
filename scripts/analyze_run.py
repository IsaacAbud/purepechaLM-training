"""Audit a completed run without executing any Python or pickle files from it."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from data import DIRECTIONS, digest, examples, normalize, read_jsonl, score_predictions, write_json, write_jsonl


def analyze(root, output, tokenizer_stats=False):
    from sacrebleu.metrics import BLEU, CHRF
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = read_jsonl(root / "data/train.jsonl")
    test = read_jsonl(root / "data/test.jsonl")
    pairs = read_jsonl(root / "data/pairs.jsonl")
    predictions = read_jsonl(root / "run/predictions.jsonl")
    metrics = json.loads((root / "run/metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    state = json.loads((root / "run/checkpoints/trainer_state.json").read_text(encoding="utf-8"))
    assert digest(pairs) == manifest["pairs_sha256"], "Hash del dataset incorrecto"
    assert digest(manifest) == config["data_manifest_sha256"], "Hash del manifiesto incorrecto"
    assert train + test == pairs, "El corte no conserva los pares"
    scores = score_predictions(test, predictions)
    expected = {(e["row_index"], e["direction"]): e for e in examples(test)}
    for p in predictions:
        e = expected[p["row_index"], p["direction"]]
        assert all(p[k] == e[k] for k in ("pair_id", "source", "reference")), "Predicción desalineada"
    for d in DIRECTIONS:
        for metric in ("n", "bleu", "chrf_pp", "hit_token_limit"):
            assert abs(scores[d][metric] - metrics["directions"][d][metric]) < 1e-10, "Las métricas no se reproducen"

    def statistics_for(subset):
        if not subset:
            return {"n": 0}
        predictions_text = [p["prediction"] for p in subset]
        references = [[p["reference"] for p in subset]]
        bleu = BLEU(tokenize="13a").corpus_score(predictions_text, references)
        return {"n": len(subset), "bleu": bleu.score,
                "chrf_pp": CHRF(word_order=2).corpus_score(predictions_text, references).score,
                "bleu_brevity_penalty": bleu.bp, "bleu_length_ratio": bleu.sys_len / bleu.ref_len,
                "normalized_exact": sum(normalize(p["prediction"]) == normalize(p["reference"]) for p in subset),
                "hit_token_limit": sum(p["hit_token_limit"] for p in subset)}

    result = {"verified": True, "training": metrics["train"],
              "steps": state["global_step"], "max_steps": state["max_steps"],
              "config": config, "directions": {}, "data": {}, "loss": []}
    if tokenizer_stats:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(root / "run/adapter", local_files_only=True, trust_remote_code=False)
        result["reference_tokenization"] = {}
        for language in ("es", "pu"):
            texts = [r[language] for r in train]
            lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
            result["reference_tokenization"][language] = {
                "reference_tokens_per_epoch": sum(lengths), "median": statistics.median(lengths),
                "mean": statistics.mean(lengths),
                "tokens_per_whitespace_word": sum(lengths) / sum(len(t.split()) for t in texts)}
    for name, rows in (("train", train), ("test", test)):
        single = [r for r in rows if len(r["es"].split()) == len(r["pu"].split()) == 1]
        result["data"][name] = {
            "n": len(rows), "single_word_both_languages": len(single),
            "single_word_purepecha_initials": dict(Counter(normalize(r["pu"])[:1] for r in single)),
            "single_word_u_or_accented_u": sum(normalize(r["pu"]).startswith(("u", "ú")) for r in single),
            "word_lengths": {l: {"single_word": sum(len(r[l].split()) == 1 for r in rows),
                                   "mean": statistics.mean(len(r[l].split()) for r in rows),
                                   "median": statistics.median(len(r[l].split()) for r in rows)} for l in ("es", "pu")}}

    review = []
    for direction in DIRECTIONS:
        src, tgt = direction.split("-")
        lookup = defaultdict(set)
        for r in train:
            lookup[normalize(r[src])].add(normalize(r[tgt]))
        subset = [p for p in predictions if p["direction"] == direction]
        for p in subset:
            item = dict(p)
            item.update(source_seen_train=normalize(p["source"]) in lookup,
                        pair_seen_train=normalize(p["reference"]) in lookup.get(normalize(p["source"]), set()),
                        normalized_exact=normalize(p["prediction"]) == normalize(p["reference"]),
                        matches_other_train_target=normalize(p["prediction"]) in lookup.get(normalize(p["source"]), set())
                        and normalize(p["prediction"]) != normalize(p["reference"]),
                        sentence_chrf_pp=CHRF(word_order=2).sentence_score(p["prediction"], [p["reference"]]).score)
            review.append(item)
        annotated = [p for p in review if p["direction"] == direction]
        groups = {"all": annotated,
                  "source_one_word": [p for p in annotated if len(p["source"].split()) == 1],
                  "source_multiple_words": [p for p in annotated if len(p["source"].split()) > 1],
                  "pair_seen_train": [p for p in annotated if p["pair_seen_train"]],
                  "pair_unseen_train": [p for p in annotated if not p["pair_seen_train"]],
                  "source_unseen_train": [p for p in annotated if not p["source_seen_train"]],
                  "without_token_limit_cases": [p for p in annotated if not p["hit_token_limit"]]}
        result["directions"][direction] = {
            "groups": {name: statistics_for(ps) for name, ps in groups.items()},
            "matches_other_train_target": sum(p["matches_other_train_target"] for p in annotated),
            "most_common_predictions": Counter(normalize(p["prediction"]) for p in annotated).most_common(10)}

    # Retrieve only exact normalized sources, taking the most frequent training
    # target (first occurrence breaks ties). No references are used to choose it.
    for direction in DIRECTIONS:
        src, tgt = direction.split("-")
        counts = defaultdict(Counter)
        for row in train:
            counts[normalize(row[src])][normalize(row[tgt])] += 1
        seen = [p for p in predictions if p["direction"] == direction and normalize(p["source"]) in counts]
        result["directions"][direction]["lookup_diagnostic"] = {
            "seen_source_test_n": len(seen),
            "lookup_normalized_exact": sum(counts[normalize(p["source"])].most_common(1)[0][0] == normalize(p["reference"]) for p in seen),
            "model_normalized_exact": sum(normalize(p["prediction"]) == normalize(p["reference"]) for p in seen),
            "train_sources_with_multiple_targets": sum(len(v) > 1 for v in counts.values())}

    logs = [x for x in state["log_history"] if "loss" in x]
    for epoch in range(1, 4):
        values = [x["loss"] for x in logs if epoch - 1 < x["epoch"] <= epoch]
        if values:
            result["loss"].append({"epoch": epoch, "mean_logged_loss": statistics.mean(values), "last_logged_loss": values[-1]})
    local_path = output / "local_tests.jsonl"
    if local_path.exists():
        result["local_checks"] = read_jsonl(local_path)
    write_json(output / "analysis.json", result)
    write_jsonl(output / "predictions_review.jsonl", review)

    lines = ["ANÁLISIS DEL PRIMER ENTRENAMIENTO: ESPAÑOL ↔ PURÉPECHA", "",
             f"Origen: {root.resolve()}",
             "Verificados: hashes de datos, corte, alineación y cobertura de predicciones; BLEU y chrF++ recalculados.",
             "No se ejecutaron los scripts ni se deserializaron los pickles del archivo de entrenamiento.", "",
             f"Finalizó: {state['global_step']}/{state['max_steps']} pasos, {metrics['train']['epoch']} épocas.",
             f"Entrenamiento: {metrics['train']['train_runtime'] / 3600:.2f} horas; pérdida media: {metrics['train']['train_loss']:.4f}.",
             "La pérdida es entropía cruzada por token con las respuestas correctas previas disponibles (teacher forcing).",
             "No es un porcentaje de aciertos ni una medida directa de traducción libre.",
             "Sin validación durante entrenamiento ni evaluación completa comparable del modelo base: no se puede demostrar sobreajuste ni medir la mejora global del fine-tuning.", "",
             "RESULTADOS (escalas de 0 a 100; NO son porcentajes de traducciones correctas)"]
    for d in DIRECTIONS:
        a = result["directions"][d]["groups"]["all"]
        lines.append(f"{d}: n={a['n']}; BLEU={a['bleu']:.3f}; chrF++={a['chrf_pp']:.3f}; coincidencias normalizadas={a['normalized_exact']}; límite de tokens={a['hit_token_limit']}.")
    lines += ["BLEU busca coincidencias de secuencias de palabras y penaliza diferencias de longitud; muchos ejemplos son palabras aisladas.",
              "chrF++ incorpora secuencias de caracteres y palabras; tolera coincidencias parciales, pero tampoco entiende el significado.",
              "La coincidencia normalizada solo aplica NFC, minúsculas y espacios; no mide corrección semántica.", "",
              "DISTRIBUCIÓN Y REFERENCIAS"]
    for part in ("train", "test"):
        a = result["data"][part]
        lines.append(f"{part}: {a['n']} pares; {a['word_lengths']['es']['single_word']} entradas de una palabra en español; {a['word_lengths']['pu']['single_word']} en purépecha.")
        lines.append(f"Entre los {a['single_word_both_languages']} pares de una palabra en ambos idiomas, {a['single_word_u_or_accented_u']} empiezan por u/ú en purépecha ({100*a['single_word_u_or_accented_u']/a['single_word_both_languages']:.1f}%).")
    lines += ["El patrón observado indica que el orden conserva estructura alfabética; el corte final produce cambio de distribución.",
              "No hay metadatos de fuente en estos pares: no se atribuye cada error a una fuente específica.",
              "Hay 58 pares del test presentes también en train tras normalización. Esto puede inflar resultados, no explicar por sí solo que sean bajos."]
    if tokenizer_stats:
        count = sum(s["reference_tokens_per_epoch"] for s in result["reference_tokenization"].values())
        lines.append(f"Las referencias de entrenamiento suman {count:,} tokens por época entre ambos idiomas, sin contar prompt ni tokens de control. Repetirlas tres veces no añade ejemplos nuevos.")
    for d in DIRECTIONS:
        a = result["directions"][d]
        lines.append(f"{d}: {a['matches_other_train_target']} salidas distintas de la referencia aparecen en train como traducción del mismo origen. Son candidatos para revisar variantes/ambigüedad, no aciertos certificados.")
        for name in ("pair_seen_train", "pair_unseen_train", "source_one_word", "source_multiple_words", "without_token_limit_cases"):
            s = a["groups"][name]
            lines.append(f"  {name}: n={s['n']}, BLEU={s['bleu']:.3f}, chrF++={s['chrf_pp']:.3f}.")
        lookup = a["lookup_diagnostic"]
        lines.append(f"  Diagnóstico de recuperación en {lookup['seen_source_test_n']} orígenes ya vistos: diccionario train por frecuencia={lookup['lookup_normalized_exact']} coincidencias normalizadas; modelo={lookup['model_normalized_exact']}. No cubre orígenes nuevos ni certifica significado.")
    lines += ["", "ERRORES DE SIGNIFICADO OBSERVABLES (dirección pu→es; referencia del corpus frente a salida)"]
    for row_index in (6473, 6474, 6475, 6482, 6504, 6510, 6749):
        p = next(p for p in predictions if p["row_index"] == row_index and p["direction"] == "pu-es")
        lines += [f"{p['pair_id']}:", f"  Entrada: {p['source']}", f"  Referencia: {p['reference']}", f"  Modelo: {p['prediction']}"]
    if "local_checks" in result:
        lines += ["", "PRUEBA LOCAL REAL (diagnóstico pequeño; no sustituye evaluar el corpus completo)"]
        for p in result["local_checks"]:
            lines.append(f"{p['direction']} | {p['model']} | {p['source']} -> {p['prediction']} | {p['seconds']} s")
        peak = max(p.get("peak_gpu_reserved_gib", 0) for p in result["local_checks"])
        lines.append(f"Máximo de VRAM reservada por PyTorch en esta prueba: {peak:.3f} GiB. Módulos de lenguaje comprobados en CUDA.")
    lines += ["", "INTERPRETACIÓN Y SIGUIENTE EXPERIMENTO",
              "1. Confirmado: el entrenamiento terminó, los resultados se reproducen y hay fallos semánticos claros respecto al corpus.",
              "2. Confirmado: hay desbalance léxico, referencias alternativas, duplicados y siete generaciones que llegaron a 1024 tokens.",
              "3. Hipótesis por comprobar: poco contexto de oración, grafías/variantes inconsistentes y capacidad insuficiente de generalización contribuyen a la calidad baja.",
              "4. Primero comparar base vs adaptador con la misma plantilla, frases y generación; un test corto local es diagnóstico, no reemplaza el benchmark completo.",
              "5. Para otro experimento: reservar un test nuevo independiente; separar train/dev/test por grupos de duplicados y, donde existan, documentos/fuentes.",
              "   Estratificar vocabulario/oraciones y fuentes. Usar dev para comparar épocas y parámetros; cambiar una variable cada vez.",
              "6. Revisar muestras con hablantes y admitir múltiples referencias cuando corresponda. No deduplicar ni modificar este experimento retrospectivamente.",
              "7. El test ya inspeccionado pasa a orientar desarrollo si sus resultados se usan para ajustar el modelo.", "",
              "ARCHIVOS",
              "analysis.json: cifras y subconjuntos reproducibles.",
              "predictions_review.jsonl: las 1440 salidas con indicadores para revisión.",
              "training_loss.png: pérdida de entrenamiento; no contiene pérdida de validación."]
    (output / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        ax.plot([x["epoch"] for x in logs], [x["loss"] for x in logs], color="#196b9c", linewidth=1.3)
        ax.set(xlabel="Época", ylabel="Pérdida de entrenamiento", title="La pérdida baja; la calidad de traducción se evalúa por separado", xlim=(0, 3))
        ax.grid(alpha=.2)
        ax.text(.99, .97, "Sin curva de validación", transform=ax.transAxes, ha="right", va="top", color="#555555")
        fig.savefig(output / "training_loss.png", dpi=170)
        plt.close(fig)
    except ImportError:
        print("matplotlib no instalado: se omite el gráfico.")
    print(json.dumps({"output": str(output.resolve()), "scores": scores}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".local/analysis/holdout90_10_v1"))
    parser.add_argument("--tokenizer-stats", action="store_true", help="Cuenta tokens de las referencias; necesita Transformers")
    args = parser.parse_args()
    analyze(args.run, args.output, args.tokenizer_stats)
