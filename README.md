# Purépecha-LM: TranslateGemma 4B + QLoRA + train/test 90/10

El [notebook](nb/Gemma3_(4B).ipynb) entrena **un adaptador bidireccional español ↔
purépecha** en Colab T4. Usa los primeros 90% de registros para entrenamiento
y evalúa pérdida, BLEU y chrF++ en el último 10% después de cada época.
Ese conjunto se usa para seguimiento de desarrollo, no como test independiente.
La configuración previa (r/alpha 16/32, 3 épocas) está conservada en la rama
`codex/config-r16-a32-3epochs-pre-embeddings`.
La configuración inicial y las herramientas de inferencia local están conservadas
en la rama `codex/baseline-holdout90-10-v1`.
La versión anterior de cinco folds está conservada en la rama
[`cross-validation`](https://github.com/IsaacAbud/purepechaLM-training/tree/cross-validation).

## Ejecutar en Colab

[Abrir el notebook de main en Colab](https://colab.research.google.com/github/IsaacAbud/purepechaLM-training/blob/main/nb/Gemma3_%284B%29.ipynb).

1. Selecciona GPU T4 e instala las dependencias antes de importar Unsloth/Transformers.
   Si Colab pide reiniciar la sesión, hazlo y continúa desde la sección 2.
2. Acepta las condiciones de [google/translategemma-4b-it](https://huggingface.co/google/translategemma-4b-it)
   y añade un token de lectura a **Secretos de Colab → HF_TOKEN**, con acceso habilitado.
3. Monta Drive y ajusta `DATASET_PATH` a tu `master.jsonl` actual.
4. Ejecuta con `SMOKE_TEST=True`: 16 pares de train, 4 de test y 2 pasos. Esta prueba
   usa una carpeta independiente y sus métricas no representan el test completo.
5. Cambia a `SMOKE_TEST=False` y ejecuta de nuevo desde la sección 3 para la corrida completa.

El notebook es autocontenido. Descarga los pesos de Hugging Face y guarda resultados
en Drive; no publica modelos ni envía datos a servicios de seguimiento.

## División del dataset

```json
{"pair_id":"pair_000001","translation":{"es":"Texto español","pu":"Texto purépecha"},"group_id":"group_10"}
```

Se conserva **cada fila, su texto y el orden actual del archivo**.
El corte es `9 * N // 10`: train recibe las filas anteriores al corte, y test el resto.
No hay un nuevo shuffle, estratificación, agrupación por fuente ni deduplicación.
La semilla `3407` se utiliza solo para entrenar. Ambas direcciones se crean después
del corte, de modo que las dos traducciones de una fila permanecen juntas.

Para **7,193 pares**:

| Conjunto | Posiciones desde 1 | Pares | Ejemplos bidireccionales |
|---|---|---:|---:|
| Train | 1–6,473 | 6,473 | 12,946 |
| Test | 6,474–7,193 | 720 | 1,440 |

El manifiesto guarda el SHA-256 del archivo cargado, el corte, los tamaños y una auditoría
de duplicados. Se escriben los conjuntos en `data/train.jsonl` y `data/test.jsonl`.
NFC, espacios y minúsculas se usan únicamente para auditar: duplicados entre train y
test pueden producir métricas optimistas. No se modifica el dataset solicitado.

## Entrenamiento y evaluación

Se carga `google/translategemma-4b-it` con revisión SHA fijada y **NF4 de 4 bits con doble
cuantización**. Se añaden adaptadores LoRA a atención, MLP, `lm_head` y `embed_tokens`;
las matrices base permanecen congeladas. La parte visual
permanece congelada. La pérdida solo supervisa la respuesta.

| Ajuste inicial | Valor |
|---|---:|
| Rank / alpha / dropout | 32 / 64 / 0.05 |
| Learning rate / épocas | 2e-4 / 4 |
| Batch por GPU / acumulación / efectivo | 1 / 16 / 16 |
| Contexto / máximo de tokens generados | 2048 / 1024 |
| Optimizador | AdamW de 8 bits |
| Checkpoints | Cada 100 pasos; últimos 2 |
| Evaluación | Pérdida + traducción completa al final de cada época |

Son parámetros iniciales ajustables. Unsloth gestiona la precisión de Gemma 3 en T4;
no se fuerza BF16. Traducciones vacías, tokens de control, secuencias demasiado largas
y métricas no finitas detienen la ejecución; no se truncan ejemplos silenciosamente.
Se mantiene el batch efectivo de 16 para conservar margen de VRAM y una comparación
clara con v1. El rank mayor, los adaptadores adicionales y dropout pueden aumentar el coste de entrenamiento.
Los módulos se seleccionan por una expresión regular con sus rutas exactas para evitar
que Unsloth convierta `lm_head` y `embed_tokens` en matrices completas entrenables.

Se conserva la plantilla original de Google en la revisión fijada y solo se añade
`pu` → `Purépecha` a su diccionario de idiomas. Si `pu` ya está ocupado, se usa
`x-purepecha`; si ambos lo están, se detiene. Entrenamiento e inferencia utilizan
`apply_chat_template` con esa misma plantilla, guardada con el adaptador junto con
sus metadatos y hashes. No se añaden tokens al vocabulario. El identificador es del
proyecto y no implica soporte previo del modelo para purépecha.

**Se evalúa el 10% reservado después de cada época**, con pérdida de respuesta y
**BLEU/chrF++ de corpus por separado para es→pu y pu→es**, greedy decoding y el
mismo límite de 1024 tokens que v1. La pérdida usa batch de evaluación 1 y no retiene
logits. Se conserva el adaptador de cada época, sus predicciones, firmas SacreBLEU y
conteo de traducciones que alcanzan el límite. `run/epoch_metrics.json` y `summary.json`
incluyen el historial. No hay early stopping ni selección automática: `run/adapter`
contiene la última época, y las anteriores quedan en `run/epochs/`.
En particular, el adaptador al terminar la tercera época queda en
`run/epochs/epoch-003-step-*/adapter/` y se conserva al terminar la cuarta.

El mismo conjunto se consulta durante desarrollo y deja de ser un test independiente.
La revisión de traducciones por hablantes sigue siendo necesaria para valorar calidad.

## Progreso, resultados y reanudación

`PROGRESS_EVERY_SECONDS = 60`, en la sección 3, controla el progreso de tokenización,
entrenamiento y traducción del test. Se muestra al inicio/final de cada etapa y
como máximo una vez por intervalo durante ella. Las métricas de entrenamiento completas
se conservan en el estado del Trainer. Se desactivan sus barras y callbacks de impresión
por paso; el lanzador además filtra barras de dependencias, incluidas las anidadas con
controles ANSI, antes de imprimir y escribir a Drive. Advertencias y errores se conservan.
Puedes cambiar el intervalo al reanudar sin alterar la identidad del experimento.
Esto reduce la salida; no garantiza que Colab no se desconecte.

```text
MyDrive/purepechaLM-training/translategemma4b_qlora_holdout90_10_v3_r32_embeddings/
  config.json                     # Configuración y revisión del modelo, sin secretos
  data/manifest.json              # Hash, corte 90/10, tamaños y auditoría
  data/pairs.jsonl                # Todas las filas con índice y conjunto
  data/train.jsonl
  data/test.jsonl
  template/                       # Plantilla original, extensión y hashes
  run/
    split.json                    # Índices exactos de train y test
    identity.json                 # Identidad de configuración y código
    process.log                   # Salida temporizada y diagnósticos de cada intento
    environment.json              # Paquetes, GPU y cuantización
    requirements-freeze.txt
    checkpoints/                  # Adaptador, optimizador, scheduler y RNG
    epochs/epoch-001-step-000810/  # Ejemplo de primera época con 7193 pares
      adapter/                    # Adaptador completo para inferencia de esta época
      identity.json
      predictions.partial.jsonl   # Recuperación de evaluación interrumpida
      predictions.jsonl
      metrics.json                # Pérdida y métricas; marcador de época completa
    epoch_metrics.json            # Historial de épocas terminadas
    adapter/                      # Adaptador final, tokenizer/processor y plantilla
    predictions.partial.jsonl     # Traducciones recuperables tras una interrupción
    predictions.jsonl             # Test completo en ambas direcciones
    metrics.json                  # Se escribe solo al completar todo el proceso
  summary.json
```

Tras una desconexión, ejecuta las celdas con el mismo archivo, configuración y nombre
de experimento. Se reanuda el último checkpoint y se reutilizan las predicciones ya
guardadas; puede perderse el trabajo posterior al checkpoint. Antes de evaluar una época
se guarda un checkpoint con optimizador y RNG. Si se interrumpe la evaluación, se
recupera con esos mismos pesos antes de continuar el entrenamiento. Se restauran los
estados aleatorios y el modo de entrenamiento después de evaluar. Un experimento completo
se omite. Los cambios de datos, código, configuración o versiones se rechazan para
evitar mezclar resultados. La carpeta v3 mantiene separados los experimentos v1, v2 y los antiguos folds.

Si falla la sección 8, su error incluye las últimas líneas y la ruta de `run/process.log`.
El código de salida por sí solo no permite diagnosticar la causa.

## Probar el modelo en Windows

`scripts/translate_local.py` carga el modelo original en la **revisión guardada en el
adaptador**, aplica PEFT y conserva la plantilla y el tokenizer del entrenamiento.
No necesita Unsloth. CUDA utiliza NF4 con doble cuantización y BF16 si la GPU lo
soporta; los módulos visuales se mantienen en CPU porque esta prueba solo traduce
texto. La precisión y el motor de inferencia pueden producir diferencias respecto
a la generación de Colab.

En este equipo está preparado `.local/inference-cuda-venv` con Python 3.12. Reutiliza
la instalación de PyTorch CUDA del entorno de Lab7 mediante un archivo `.pth` local;
el entorno de Lab7 no se modifica. Para preparar otro equipo, crea un entorno,
instala [PyTorch con CUDA](https://pytorch.org/get-started/locally/) y después
`python -m pip install -r requirements-local.txt`. `--device cpu` carga FP32 sin
cuantización, requiere mucha más RAM y resulta más lento.

El ZIP del primer run está extraído en
`.local/runs/translategemma4b_qlora_holdout90_10_v1/`. Contiene un **adaptador** de unos
60 MB; también se necesitan los pesos del modelo base. La primera carga los descarga
de Hugging Face. Acepta su licencia e inicia sesión sin escribir tokens en el código:

```powershell
& .\.local\inference-cuda-venv\Scripts\hf.exe auth login
```

Desde esta carpeta, abre una sesión que conserva el modelo cargado:

```powershell
.\probar-modelo.cmd
.\probar-modelo.cmd --compare-base
```

En el programa, `/es-pu` selecciona español → purépecha; `/pu-es` selecciona
purépecha → español; `/salir` termina. Usa frases cortas al empezar. El límite inicial
es 128 tokens y se informa si se alcanza. Las pruebas quedan en
`.local/analysis/holdout90_10_v1/manual_tests.jsonl`.

También puedes ejecutar una sola prueba o revisar el acceso sin cargar los pesos:

```powershell
$adapter = '.local/runs/translategemma4b_qlora_holdout90_10_v1/run/adapter'
$python = '.local/inference-cuda-venv/Scripts/python.exe'
& $python scripts/translate_local.py $adapter --check
& $python scripts/translate_local.py $adapter pu-es 'Uíchu' --max-new-tokens 64 --compare-base
& $python scripts/translate_local.py $adapter es-pu 'Perro' --offline
```

`--compare-base` desactiva el adaptador para obtener una segunda salida con el mismo
prompt y configuración. Esta comparación manual no sustituye evaluar el corpus
completo. `--test-file casos.jsonl` admite varios registros con `direction`, `source`
y `reference` opcional, conservando el modelo cargado. Se verificaron seis casos
locales (12 salidas con/sin adaptador), sin conexión, con un máximo de 2.94 GiB de
VRAM reservada por PyTorch. Se conserva explícitamente la distribución CUDA al
añadir PEFT para evitar que vuelva a mover el lenguaje a CPU.

La RTX 3050 Ti de este equipo tiene 4 GiB: el contexto y las generaciones
largas pueden agotar VRAM. El programa no trunca entradas silenciosamente ni cambia
automáticamente de modelo o precisión al fallar.

Para recalcular métricas, revisar duplicados/distribución y generar un informe de
un run terminado sin ejecutar código del ZIP:

```powershell
& $python scripts/analyze_run.py .local/runs/translategemma4b_qlora_holdout90_10_v1 --tokenizer-stats
```

Produce `analysis.txt`, `analysis.json`, `predictions_review.jsonl` y, si hay
matplotlib, `training_loss.png` en `.local/analysis/holdout90_10_v1/`.

## Comprobaciones del código

```powershell
python -m pip install pytest jinja2 sacrebleu==2.5.1
python scripts/build_notebook.py
python -m pytest -q
python scripts/data.py RUTA_AL_MASTER_JSONL .local/holdout
```

El generador incorpora los scripts fuente al notebook. Las pruebas de CPU comprueban
el corte 90/10, conservación de filas y orden, separación de direcciones, duplicados,
plantilla y máscara de pérdida, cobertura y métricas del test, progreso temporizado,
barras anidadas, diagnósticos del subproceso y sincronización del notebook.
La instalación CUDA, VRAM y entrenamiento real requieren la prueba corta en Colab T4.
