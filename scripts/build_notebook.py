"""Build a standalone Colab notebook from the checked-in Python source."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def add(kind, source):
        source = textwrap.dedent(source).strip() + "\n"
        cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
    # TranslateGemma 4B · español ↔ purépecha · QLoRA · train/test 90/10

    **Un solo adaptador bidireccional**. Se entrena con los primeros `floor(0.9 × N)`
    pares y se reserva el resto (último 10%, redondeado hacia arriba) para test.
    Se conserva el orden existente de `master.jsonl`. No se vuelve a
    barajar, estratificar ni deduplicar. Ambas direcciones se crean después del corte.

    Al terminar cada época se evalúa la pérdida y se traduce todo el 10% reservado
    para calcular BLEU y chrF++ por dirección. Ese conjunto se usa para seguimiento
    de desarrollo, no como test independiente. Se conserva el adaptador de cada época
    y el final; no hay early stopping ni selección automática. Progreso cada 60 segundos.

    Ejecuta las celdas en orden en **Colab → Entorno de ejecución → Cambiar tipo → T4**.
    Primero usa `SMOKE_TEST=True` para comprobar instalación y VRAM. Después cambia a
    `False` y ejecuta desde configuración para el entrenamiento y test completos.
    Datos, adaptador y checkpoints se guardan en Drive. El notebook es autocontenido.
    """)
    add("markdown", """
    ## 1. Instalación

    Ejecuta esto antes de importar Unsloth/Transformers. Se conservan las versiones CUDA
    de PyTorch del runtime. Si Colab solicita reiniciar la sesión, hazlo y continúa desde
    la siguiente sección. Si ya habías importado las bibliotecas en esta sesión, reiníciala.
    La primera instalación y compilación pueden tardar varios minutos.
    """)
    requirements = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    add("code", f"""
    import importlib.metadata
    from pathlib import Path
    import subprocess
    import sys

    WORK = Path('/content/purepecha_holdout')
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'requirements-colab.txt').write_text({requirements!r}, encoding='utf-8')
    constraints = []
    for name in ('torch', 'torchvision', 'torchaudio', 'triton'):
        try:
            constraints.append(name + '==' + importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            pass
    (WORK / 'runtime-constraints.txt').write_text('\\n'.join(constraints), encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(WORK / 'requirements-colab.txt'),
                    '-c', str(WORK / 'runtime-constraints.txt')], check=True)
    print('Instalación terminada. Continúa desde la sección 2 en una sesión sin imports previos de entrenamiento.')
    """)
    add("markdown", """
    ## 2. Drive y acceso al modelo

    En Hugging Face acepta las condiciones de
    [google/translategemma-4b-it](https://huggingface.co/google/translategemma-4b-it).
    Crea un token nuevo con acceso de lectura a este modelo. En el icono de llave 🔑 de
    Colab crea el secreto **HF_TOKEN** y activa el acceso para este notebook.
    No pegues el token en las celdas.

    Drive pedirá autorización para montarse. El acceso a la GPU se comprueba sin cargar
    bibliotecas de entrenamiento en el proceso principal: el entrenamiento tendrá su proceso.
    """)
    add("code", """
    import os
    import subprocess
    import sys
    from pathlib import Path
    from google.colab import drive, userdata

    WORK = Path('/content/purepecha_holdout')
    WORK.mkdir(parents=True, exist_ok=True)
    drive.mount('/content/drive')
    try:
        os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    except Exception:
        raise RuntimeError('Crea el secreto HF_TOKEN y habilita el acceso del notebook.') from None
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('HF_TOKEN está vacío.')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['WANDB_DISABLED'] = 'true'
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], check=True)
    print('Drive y secreto disponibles. El valor del token no se muestra ni se guarda en los resultados.')
    """)
    add("markdown", """
    ## 3. Configuración

    Ajusta `DATASET_PATH` a tu archivo actual, con campos `translation.es` y
    `translation.pu`. Para 7,193 pares: train = 6,473 (filas 1–6,473), test = 720
    (filas 6,474–7,193). Se generan 12,946 ejemplos de train y 1,440 de test.

    La prueba corta usa 16 pares de train, 4 de test y 2 pasos en otra carpeta;
    sus resultados solo comprueban funcionamiento. Usa `SMOKE_TEST=False` para
    la ejecución completa. No se reutilizan los checkpoints de cross-validation.
    `PROGRESS_EVERY_SECONDS` controla la salida de todas las etapas (60 por defecto).
    Configuración v3: rank 32, alpha 64, dropout 0.05, LR 2e-4, 4 épocas,
    batch 1 con acumulación de 16 (efectivo 16) y contexto 2048.
    AdamW de 8 bits y LoRA en atención, MLP, `lm_head` y `embed_tokens`.
    El adaptador de la tercera época se conserva aunque se complete la cuarta.
    Unsloth gestiona la precisión en T4. El dropout puede reducir la velocidad.
    """)
    add("code", """
    DATASET_PATH = Path('/content/drive/MyDrive/Purepecha-LM/master.jsonl')
    OUTPUT_BASE = Path('/content/drive/MyDrive/purepechaLM-training')
    EXPERIMENT_NAME = 'translategemma4b_qlora_holdout90_10_v3_r32_embeddings'
    SMOKE_TEST = True
    PROGRESS_EVERY_SECONDS = 60
    SEED = 3407  # Solo entrenamiento; la división conserva el orden del archivo.
    MODEL_ID = 'google/translategemma-4b-it'
    MODEL_REVISION = '10042cb0e6e7fdce748996a71dc3dc432a4e0c89'  # Misma base que v1.
    ES_KEY = 'translation.es'
    PU_KEY = 'translation.pu'
    MAX_SEQ_LENGTH = 2048
    MAX_NEW_TOKENS = 1024
    EPOCHS = 4
    LEARNING_RATE = 2e-4
    LORA_R = 32
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.05
    LORA_TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                           'gate_proj', 'up_proj', 'down_proj', 'lm_head', 'embed_tokens']
    OPTIMIZER = 'adamw_8bit'
    EVALUATION_STRATEGY = 'epoch'
    GRADIENT_ACCUMULATION_STEPS = 16
    SAVE_STEPS = 100

    EXPERIMENT_DIR = OUTPUT_BASE / (EXPERIMENT_NAME + ('_smoke' if SMOKE_TEST else ''))
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    print('Modo:', 'PRUEBA CORTA' if SMOKE_TEST else 'ENTRENAMIENTO ÚNICO + TEST 90/10')
    print('Resultados:', EXPERIMENT_DIR)
    """)
    add("markdown", """
    ## 4. Localizar el dataset

    Se usa el archivo montado en Drive. Si la ruta no existe, puedes intentar la descarga
    por el ID compartido. `gdown` solo funciona si tu archivo permite ese acceso; el montaje
    de Drive es la vía preferida para un archivo privado. La celda no cambia permisos.
    """)
    add("code", """
    DOWNLOAD_FROM_LINK = False  # Solo si no utilizas una ruta de tu Drive montado.
    DRIVE_FILE_ID = '1r-KYpmdHEPwWMLPGiRZILZLT-Y7u5v7q'
    if DOWNLOAD_FROM_LINK:
        import gdown
        downloaded = WORK / 'master.jsonl'
        result = gdown.download(id=DRIVE_FILE_ID, output=str(downloaded), quiet=False)
        if result is None:
            raise RuntimeError('No se pudo descargar. Usa la ruta del archivo en Drive montado.')
        DATASET_PATH = downloaded
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f'Corrige DATASET_PATH: {DATASET_PATH}')
    print('Archivo:', DATASET_PATH, '| bytes:', DATASET_PATH.stat().st_size)
    """)
    add("markdown", """
    ## 5. Código del experimento

    Estas celdas materializan los scripts en `/content/purepecha_holdout`. Están incluidos
    en el notebook para poder ejecutarlo antes de publicar el repositorio en GitHub.
    """)
    for name in ("data.py", "translation_template.py", "progress.py", "evaluation.py", "train.py", "translate.py"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        add("code", "%%writefile /content/purepecha_holdout/" + name + "\n" + source)
    add("markdown", """
    ## 6. Preparar y comprobar train/test 90/10

    Se conservan todas las filas y su texto, sin barajar ni deduplicar. Ambas direcciones
    de una fila pertenecen siempre al mismo conjunto. `row_index` es su posición desde 0.
    Se guardan `data/train.jsonl`, `data/test.jsonl` y un manifiesto con hash del archivo.
    La normalización se usa solo para auditar repeticiones. Duplicados entre train y test
    pueden dar métricas optimistas; el reporte los muestra sin alterar el corte solicitado.
    """)
    add("code", """
    import importlib
    import json
    import sys
    sys.path.insert(0, str(WORK))
    import data
    importlib.reload(data)

    rows, manifest = data.prepare(DATASET_PATH, EXPERIMENT_DIR / 'data', es_key=ES_KEY, pu_key=PU_KEY)
    print('Pares:', manifest['n_pairs'])
    print('Train:', manifest['train_pairs'], '| Test:', manifest['test_pairs'])
    print('SHA-256 del archivo de Drive:', manifest['input_sha256'])
    print('Auditoría de repeticiones (no modifica los datos):')
    print(json.dumps(manifest['duplicates'], ensure_ascii=False, indent=2))
    """)
    add("markdown", """
    ## 7. Fijar el checkpoint base y guardar la configuración

    Se fija la misma revisión SHA del modelo base que v1 para comparar configuraciones.
    Se conserva para este entrenamiento y sus reanudaciones. Cambiar datos, prompt, código o hiperparámetros
    exige un nombre de experimento nuevo. No se escribe el token en la configuración.

    Se descarga la plantilla del repositorio original de Google en la revisión fijada y
    se añade únicamente una entrada a su diccionario de idiomas: `pu` → `Purépecha`.
    Antes se comprueba que `pu` no esté ocupado; si lo está, se usa `x-purepecha`.
    Si ambos están ocupados, se detiene sin sobrescribir ningún idioma existente.
    Las instrucciones, delimitadores y estructura originales se conservan. Entrenamiento
    e inferencia usan `apply_chat_template` con la misma plantilla, guardada con el adaptador.
    El nuevo identificador es del proyecto; la capacidad de traducir se aprende del dataset.
    """)
    add("code", """
    from huggingface_hub import hf_hub_download
    config_path = EXPERIMENT_DIR / 'config.json'
    previous = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else None
    model_revision = MODEL_REVISION
    # Comprueba acceso a un archivo gated antes de iniciar una carga pesada.
    hf_hub_download(MODEL_ID, 'config.json', revision=model_revision)
    import translation_template
    importlib.reload(translation_template)
    template_metadata = translation_template.prepare_template(MODEL_ID, model_revision, EXPERIMENT_DIR / 'template')
    config = dict(
        model_id=MODEL_ID, model_revision=model_revision,
        data_manifest_sha256=data.digest(manifest), prompt_version=data.PROMPT_VERSION,
        template=template_metadata,
        code_sha256={name: data.digest((WORK / name).read_text(encoding='utf-8'))
                     for name in ('data.py', 'translation_template.py', 'progress.py', 'evaluation.py', 'train.py', 'translate.py')},
        seed=SEED, smoke_test=SMOKE_TEST, epochs=EPOCHS, learning_rate=LEARNING_RATE,
        lora_r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        lora_target_modules=LORA_TARGET_MODULES, optimizer=OPTIMIZER,
        evaluation_strategy=EVALUATION_STRATEGY,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        max_seq_length=MAX_SEQ_LENGTH, max_new_tokens=MAX_NEW_TOKENS, save_steps=SAVE_STEPS,
    )
    if previous is not None and previous != config:
        raise ValueError('Configuración distinta. Cambia EXPERIMENT_NAME o restaura la configuración anterior.')
    data.write_json(config_path, config)
    print('Modelo:', MODEL_ID, '| revisión:', model_revision)
    print('Configuración guardada sin credenciales.')
    print('Código de purépecha:', template_metadata['language_code'], '| pu ya usado por:', template_metadata['pu_already_used_by'])
    """)
    add("markdown", """
    ## 8. Entrenar una vez y evaluar el test

    Se carga la base en NF4 de 4 bits con doble cuantización y se crea un LoRA nuevo.
    La pérdida se calcula solo sobre la traducción de salida. No se truncan frases:
    si una supera el contexto, se detiene. Al terminar cada época se evalúa la pérdida
    con batch 1 y sin acumular logits, y se traducen todos los pares reservados en ambas
    direcciones con greedy decoding. Se calculan BLEU y chrF++ por dirección.
    El 10% se usa para seguimiento de desarrollo. No se modifica el dataset ni el corte.

    Checkpoints con optimizador cada 100 pasos y antes de cada evaluación, dos conservados.
    Cada época guarda su adaptador y resultados en `run/epochs/`, incluida la tercera
    en `epoch-003-step-*/adapter/`; estos adaptadores no se rotan con los checkpoints.
    Al reconectar con el mismo experimento se recupera una evaluación interrumpida desde el checkpoint exacto
    y sus traducciones parciales antes de continuar. El adaptador final queda en `run/adapter`.
    La generación final reutiliza los resultados de la última época. Un experimento completo se omite.

    Se desactivan las barras por registro en el entrenador y se usa progreso temporizado
    durante tokenización, entrenamiento y traducción. La celda también filtra barras de
    dependencias, incluidas las anidadas con controles ANSI. Pantalla y `run/process.log`
    reciben progreso cada `PROGRESS_EVERY_SECONDS`, además del inicio/final de etapa.
    Advertencias y errores se conservan. El intervalo puede cambiarse al reanudar sin
    modificar la identidad del experimento. Esto reduce salida; Colab aún puede desconectarse.
    """)
    add("code", r"""
    from collections import deque
    from datetime import datetime, timezone
    import math
    import os
    import subprocess
    import sys
    import re
    import time
    if not math.isfinite(PROGRESS_EVERY_SECONDS) or PROGRESS_EVERY_SECONDS <= 0:
        raise ValueError('PROGRESS_EVERY_SECONDS debe ser positivo y finito.')
    ansi_pattern = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
    progress_pattern = re.compile(r'\s*(?:[^\r\n]*?:\s*)?\d+%\|.*\|\s*(\d+)/(\d+)\s*\[[^\r\n]*\]\s*')
    print('Iniciando entrenamiento único y test en proceso nuevo…', flush=True)
    log_path = config_path.parent / 'run' / 'process.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail = deque(maxlen=40)
    last_progress_time = None
    command = [sys.executable, '-u', str(WORK / 'train.py'), '--config', str(config_path)]
    child_env = dict(os.environ, PROGRESS_EVERY_SECONDS=str(PROGRESS_EVERY_SECONDS),
                     HF_HUB_DISABLE_PROGRESS_BARS='1', HF_DATASETS_DISABLE_PROGRESS_BARS='1')
    with log_path.open('a', encoding='utf-8') as log:
        log.write(f'\n=== {datetime.now(timezone.utc).isoformat()} | single run ===\n')
        log.flush()
        with subprocess.Popen(command, cwd=str(WORK), env=child_env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', bufsize=1) as process:
            try:
                for raw_line in process.stdout:
                    line = ansi_pattern.sub('', raw_line)
                    if not line.strip():
                        continue
                    progress = progress_pattern.fullmatch(line)
                    if progress:
                        now = time.perf_counter()
                        current, total = map(int, progress.groups())
                        if (last_progress_time is not None and current < total
                                and now - last_progress_time < PROGRESS_EVERY_SECONDS):
                            continue
                        last_progress_time = now
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                    tail.append(line)
                returncode = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    if returncode:
        raise RuntimeError(
            f'El proceso terminó con código {returncode}. Registro: {log_path}\n'
            + 'Últimas líneas del proceso:\n' + ''.join(tail))
    print('Prueba corta terminada. Para el experimento completo: SMOKE_TEST=False y ejecuta desde sección 3.'
          if SMOKE_TEST else 'Entrenamiento y test terminados.')
    """)
    add("markdown", """
    ## 9. Resultados por época y del adaptador final

    Se comprueba que cada par del test tenga exactamente una predicción por dirección.
    `summary.json` contiene BLEU y chrF++ de corpus con sus firmas SacreBLEU y conteo de
    traducciones que alcanzaron el límite de tokens. No hay promedios entre folds.
    `run/epoch_metrics.json` y `summary.json` incluyen pérdida y métricas por época;
    las predicciones y adaptadores de cada época están en `run/epochs/`.
    El adaptador final está listo para inferencia. El conjunto reservado tiene función
    de desarrollo. La revisión de traducciones por hablantes sigue siendo necesaria.
    """)
    add("code", """
    if SMOKE_TEST:
        print('Prueba corta: no se genera un resumen del test completo.')
    else:
        summary = data.summarize(EXPERIMENT_DIR)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print('Predicciones:', EXPERIMENT_DIR / 'run' / 'predictions.jsonl')
        print('Adaptador:', EXPERIMENT_DIR / 'run' / 'adapter')
    """)
    add("markdown", """
    ## 10. Probar un adaptador (opcional)

    Esta celda reutiliza el mismo prompt del entrenamiento. Actívala después de completar
    el entrenamiento. Carga la base y el adaptador en otro proceso para liberar la memoria al salir.
    """)
    add("code", """
    TRY_TRANSLATION = False
    if TRY_TRANSLATION:
        subprocess.run([sys.executable, str(WORK / 'translate.py'),
                        str(EXPERIMENT_DIR / 'run' / 'adapter'),
                        'es-pu', 'Buenos días'], check=True, cwd=str(WORK))
    """)
    add("markdown", """
    ## Fuentes y alcance

    Adaptación del [notebook Gemma 3 (4B) de Unsloth](https://github.com/unslothai/notebooks/blob/main/nb/Gemma3_(4B).ipynb).
    Consulta el [modelo y sus requisitos de prompting](https://huggingface.co/google/translategemma-4b-it),
    los [ajustes de precisión de Gemma 3 en Unsloth](https://unsloth.ai/blog/gemma3) y la
    [documentación de TRL 0.22.2](https://huggingface.co/docs/trl/v0.22.2/sft_trainer).
    La configuración fue revisada con esas fuentes; las pruebas de CPU no sustituyen
    la prueba real de instalación, VRAM y entrenamiento en tu sesión T4 de Colab.
    """)
    notebook = {"cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"name": "Gemma3_(4B).ipynb", "provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    destination = ROOT / "nb" / "Gemma3_(4B).ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {destination}: {len(cells)} cells, no outputs.")


if __name__ == "__main__":
    build()
