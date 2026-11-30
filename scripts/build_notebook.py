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
    # TranslateGemma 4B · español ↔ purépecha · QLoRA · 5 folds

    **Cinco adaptadores bidireccionales independientes**, con folds consecutivos de tamaño
    casi idéntico (diferencia máxima: un par). Se conserva el orden actual de `master.jsonl`,
    que ya fue barajado previamente. No se vuelve a barajar al dividir los folds.
    No se estratifica por fuente ni se utiliza `group_id`. Las dos direcciones se crean
    después de dividir. Cada fold se carga de nuevo desde el mismo checkpoint de Google.

    Ejecuta las celdas en orden en **Colab → Entorno de ejecución → Cambiar tipo → T4**.
    Primero ejecuta la prueba corta (`SMOKE_TEST=True`). Después cambia a `False` y ejecuta
    de nuevo desde configuración para entrenar los cinco folds completos.

    Este notebook contiene el código necesario: puedes subirlo directamente a Colab sin
    publicar cambios en GitHub. Los datos, adaptadores y checkpoints se guardan en tu Drive.
    El notebook de Unsloth enlazado originalmente abre su repositorio, no esta adaptación.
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

    WORK = Path('/content/purepecha_cv')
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
    No pegues el token en las celdas. Revoca el token que compartiste en el chat.

    Drive pedirá autorización para montarse. El acceso a la GPU se comprueba sin cargar
    bibliotecas de entrenamiento en el proceso principal: cada fold tendrá su proceso.
    """)
    add("code", """
    import os
    import subprocess
    import sys
    from pathlib import Path
    from google.colab import drive, userdata

    WORK = Path('/content/purepecha_cv')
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

    `DATASET_PATH` debe apuntar a tu archivo actual. Si está en otra carpeta, cambia solo
    esa ruta. No se usa automáticamente otra copia ni se sustituye el archivo.
    Con 7,193 pares los folds tendrán 1,439 / 1,439 / 1,439 / 1,438 / 1,438 pares.
    Se admiten los campos `translation.es` y `translation.pu`.

    La prueba corta usa 16 pares de entrenamiento, 4 de validación y 2 pasos en fold 0.
    Sus archivos se guardan en otra carpeta y **no cuentan como validación cruzada**.
    Al pasar a `SMOKE_TEST=False`, `RUN_FOLDS=[0,1,2,3,4]` ejecuta el experimento completo.
    También puedes seleccionar un fold por sesión, conservando el mismo `EXPERIMENT_NAME`.

    Los hiperparámetros son un punto de partida, no una búsqueda optimizada: rank 8,
    alpha 16, LR 1e-4, 3 épocas, batch 1 con acumulación de 16 y contexto 2048.
    No se fuerza BF16 en T4; Unsloth gestiona la precisión especial de Gemma 3.
    """)
    add("code", """
    DATASET_PATH = Path('/content/drive/MyDrive/Purepecha-LM/master.jsonl')
    OUTPUT_BASE = Path('/content/drive/MyDrive/purepechaLM-training')
    EXPERIMENT_NAME = 'translategemma4b_qlora_cv5_template_v4'
    SMOKE_TEST = True
    RUN_FOLDS = [0, 1, 2, 3, 4]
    SEED = 3407  # Solo entrenamiento; no se usa para dividir los folds.
    MODEL_ID = 'google/translategemma-4b-it'
    ES_KEY = 'translation.es'
    PU_KEY = 'translation.pu'
    MAX_SEQ_LENGTH = 2048
    MAX_NEW_TOKENS = 1024
    EPOCHS = 3
    LEARNING_RATE = 1e-4
    LORA_R = 8
    LORA_ALPHA = 16
    GRADIENT_ACCUMULATION_STEPS = 16
    SAVE_STEPS = 100

    EXPERIMENT_DIR = OUTPUT_BASE / (EXPERIMENT_NAME + ('_smoke' if SMOKE_TEST else ''))
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    print('Modo:', 'PRUEBA CORTA' if SMOKE_TEST else 'CROSS VALIDATION COMPLETA')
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

    Estas celdas materializan los scripts en `/content/purepecha_cv`. Están incluidos
    en el notebook para poder ejecutarlo antes de publicar el repositorio en GitHub.
    """)
    for name in ("cv_data.py", "cv_template.py", "train_fold.py", "translate.py"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        add("code", "%%writefile /content/purepecha_cv/" + name + "\n" + source)
    add("markdown", """
    ## 6. Preparar y comprobar los cinco folds

    Se toman bloques consecutivos en el orden actual del archivo, sin volver a barajarlo.
    Para 7,193 pares, las posiciones (desde 1) son: 1–1,439; 1,440–2,878;
    2,879–4,317; 4,318–5,755; 5,756–7,193.
    Se conservan texto y filas: no hay deduplicación ni estratificación. `row_index` es
    la identidad de cada fila; ambas direcciones se mantienen en su fold.

    El reporte de duplicados usa NFC, espacios y minúsculas **solo para auditar**.
    Puede haber textos o pares repetidos entre folds al conservar el archivo original;
    en ese caso las métricas no miden exclusivamente traducciones no vistas.
    """)
    add("code", """
    import importlib
    import json
    import sys
    sys.path.insert(0, str(WORK))
    import cv_data
    importlib.reload(cv_data)

    rows, manifest = cv_data.prepare(DATASET_PATH, EXPERIMENT_DIR / 'data',
                                     n_folds=5, es_key=ES_KEY, pu_key=PU_KEY)
    print('Pares:', manifest['n_pairs'])
    print('SHA-256 del archivo de Drive:', manifest['input_sha256'])
    print('Fold | train pares | validation pares | train ejemplos ↔ | validation ejemplos ↔')
    for fold, n_val in enumerate(manifest['fold_sizes']):
        n_train = manifest['n_pairs'] - n_val
        print(f'{fold:4d} | {n_train:11d} | {n_val:16d} | {2*n_train:16d} | {2*n_val:21d}')
    print('Auditoría de repeticiones (no modifica los datos):')
    print(json.dumps(manifest['duplicates'], ensure_ascii=False, indent=2))
    print('Primer par (el prompt se renderiza con la plantilla oficial al cargar el tokenizer):')
    print(rows[0]['es'], '↔', rows[0]['pu'])
    """)
    add("markdown", """
    ## 7. Fijar el checkpoint base y guardar la configuración

    La primera ejecución resuelve la revisión de Hugging Face a un SHA y la conserva
    para los cinco folds y reanudaciones. Cambiar datos, prompt, código o hiperparámetros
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
    from huggingface_hub import HfApi, hf_hub_download
    config_path = EXPERIMENT_DIR / 'config.json'
    previous = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else None
    model_revision = previous['model_revision'] if previous else HfApi().model_info(MODEL_ID).sha
    # Comprueba acceso a un archivo gated antes de iniciar una carga pesada.
    hf_hub_download(MODEL_ID, 'config.json', revision=model_revision)
    import cv_template
    importlib.reload(cv_template)
    template_metadata = cv_template.prepare_template(MODEL_ID, model_revision, EXPERIMENT_DIR / 'template')
    config = dict(
        model_id=MODEL_ID, model_revision=model_revision,
        data_manifest_sha256=cv_data.digest(manifest), prompt_version=cv_data.PROMPT_VERSION,
        template=template_metadata,
        code_sha256={name: cv_data.digest((WORK / name).read_text(encoding='utf-8'))
                     for name in ('cv_data.py', 'cv_template.py', 'train_fold.py', 'translate.py')},
        seed=SEED, smoke_test=SMOKE_TEST, epochs=EPOCHS, learning_rate=LEARNING_RATE,
        lora_r=LORA_R, lora_alpha=LORA_ALPHA,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        max_seq_length=MAX_SEQ_LENGTH, max_new_tokens=MAX_NEW_TOKENS, save_steps=SAVE_STEPS,
    )
    if previous is not None and previous != config:
        raise ValueError('Configuración distinta. Cambia EXPERIMENT_NAME o restaura la configuración anterior.')
    cv_data.write_json(config_path, config)
    print('Modelo:', MODEL_ID, '| revisión:', model_revision)
    print('Configuración guardada sin credenciales.')
    print('Código de purépecha:', template_metadata['language_code'], '| pu ya usado por:', template_metadata['pu_already_used_by'])
    """)
    add("markdown", """
    ## 8. Entrenar y evaluar

    Cada proceso carga la base en 4 bits NF4 con doble cuantización, crea un LoRA nuevo
    y calcula la pérdida **solo sobre la traducción de salida**. No se truncan frases
    silenciosamente: si una supera el contexto, se detiene antes de entrenar ese fold.
    La pérdida de validación se registra por época y el modelo final usa las épocas
    prefijadas; no se selecciona el mejor checkpoint con el fold externo.

    Al final se traducen todos los pares de validación en ambas direcciones con greedy
    decoding, y se calculan **chrF++ y BLEU separados por dirección**. La generación
    completa puede tardar bastante en una T4. No se estima una duración sin medirla.

    Checkpoints con estado de optimizador cada 100 pasos en Drive, dos conservados por
    fold. Al reconectar, ejecuta el notebook con el mismo nombre: los folds completos
    se omiten y los incompletos reanudan el último checkpoint. Se puede perder el trabajo
    posterior al último checkpoint si Colab interrumpe. No hay publicación automática.

    La salida de cada proceso se muestra en esta celda y se conserva en
    `fold_N/process.log` (incluidos errores de importación). Si falla, el mensaje incluye
    las últimas 40 líneas y la ruta del registro completo. Comparte ese error interno
    para diagnosticar la causa; el código de salida por sí solo no la identifica.
    Las barras se limitan a una actualización cada `PROGRESS_EVERY_SECONDS` (60 segundos
    por defecto), tanto en pantalla como en Drive. Las métricas, advertencias, errores
    y el final de cada barra se conservan. Esto reduce la salida; no evita los límites
    de sesión de Colab. Puedes sustituir solo esta celda para reanudar el mismo experimento.
    """)
    add("code", """
    from collections import deque
    from datetime import datetime, timezone
    import subprocess
    import sys
    import re
    import time
    PROGRESS_EVERY_SECONDS = 60  # Cambia a 120 para mostrar progreso cada dos minutos.
    if PROGRESS_EVERY_SECONDS < 0:
        raise ValueError('PROGRESS_EVERY_SECONDS no puede ser negativo.')
    progress_pattern = re.compile(r'\\s*\\d+%\\|.*\\|\\s*(\\d+)/(\\d+)\\s*\\[[^\\r\\n]*\\]\\s*')
    selected_folds = [0] if SMOKE_TEST else RUN_FOLDS
    if not selected_folds or any(type(f) is not int or f not in range(5) for f in selected_folds):
        raise ValueError('RUN_FOLDS debe contener índices entre 0 y 4.')
    for fold in dict.fromkeys(selected_folds):
        print(f'Iniciando fold {fold} en proceso nuevo…', flush=True)
        log_path = config_path.parent / f'fold_{fold}' / 'process.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tail = deque(maxlen=40)
        last_progress_time = None
        command = [sys.executable, '-u', str(WORK / 'train_fold.py'),
                   '--config', str(config_path), '--fold', str(fold)]
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\\n=== {datetime.now(timezone.utc).isoformat()} | fold {fold} ===\\n')
            log.flush()
            with subprocess.Popen(command, cwd=str(WORK), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                  errors='replace', bufsize=1) as process:
                try:
                    for line in process.stdout:
                        # Piped tqdm uses carriage returns; text mode yields a line per refresh.
                        # Filter before printing AND writing to Drive, preserving diagnostics.
                        if not line.strip():
                            continue
                        progress = progress_pattern.fullmatch(line)
                        if progress:
                            now = time.monotonic()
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
                f'Fold {fold} terminó con código {returncode}. Registro: {log_path}\\n'
                + 'Últimas líneas del proceso:\\n' + ''.join(tail))
    print('Prueba corta terminada. Para CV completa: SMOKE_TEST=False y vuelve a ejecutar desde sección 3.'
          if SMOKE_TEST else 'Folds seleccionados terminados.')
    """)
    add("markdown", """
    ## 9. Resultados de validación cruzada

    Solo se agregan resultados cuando los cinco folds completos tienen todas las
    predicciones esperadas. Se guardan media y desviación estándar entre folds, y
    métricas de corpus sobre todas las predicciones fuera de entrenamiento (OOF).
    Un corpus OOF y el promedio de BLEU por fold no son la misma estadística.

    Los cinco adaptadores sirven para la evaluación. Para producir un único modelo
    final, después se necesita un entrenamiento separado con todos los pares y los
    hiperparámetros elegidos; no se mezclan pesos de los cinco adaptadores.
    La revisión de traducciones por hablantes sigue siendo necesaria para valorar calidad.
    """)
    add("code", """
    if SMOKE_TEST:
        print('Prueba corta: no se genera un resumen de CV.')
    else:
        missing = [f for f in range(5) if not (EXPERIMENT_DIR / f'fold_{f}' / 'metrics.json').exists()]
        if missing:
            print('Faltan folds:', missing, '| Ajusta RUN_FOLDS y ejecuta la sección 8.')
        else:
            summary = cv_data.summarize(EXPERIMENT_DIR)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print('OOF:', EXPERIMENT_DIR / 'oof_predictions.jsonl')
            print('Adaptadores:', EXPERIMENT_DIR / 'fold_0/adapter', '… fold_4/adapter')
    """)
    add("markdown", """
    ## 10. Probar un adaptador (opcional)

    Esta celda reutiliza el mismo prompt del entrenamiento. Actívala después de completar
    un fold. Carga la base y el adaptador en otro proceso para liberar la memoria al salir.
    """)
    add("code", """
    TRY_TRANSLATION = False
    if TRY_TRANSLATION:
        subprocess.run([sys.executable, str(WORK / 'translate.py'),
                        str(EXPERIMENT_DIR / 'fold_0' / 'adapter'),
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
