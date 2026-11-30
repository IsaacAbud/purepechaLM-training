# Purépecha-LM: TranslateGemma 4B + QLoRA + 5 folds

El [notebook](nb/Gemma3_(4B).ipynb) configura **cinco modelos bidireccionales independientes**
para español ↔ purépecha en Colab T4.

## Ejecutar en Colab

[Abrir la versión publicada de este repositorio](https://colab.research.google.com/github/IsaacAbud/purepechaLM-training/blob/main/nb/Gemma3_%284B%29.ipynb).
Ese enlace muestra la versión de GitHub. Para ejecutar los cambios locales antes de
publicarlos, usa **Colab → Archivo → Subir notebook** y selecciona `nb/Gemma3_(4B).ipynb`.
El notebook es autocontenido. El enlace original de Unsloth abre su ejemplo genérico.

1. Selecciona GPU T4 e instala las dependencias antes de importar Unsloth/Transformers.
   Reinicia la sesión si Colab lo pide o si ya habías importado esas bibliotecas.
2. Acepta las condiciones del [modelo de Google](https://huggingface.co/google/translategemma-4b-it).
   Guarda un token nuevo de lectura en **Secretos de Colab → HF_TOKEN**, con acceso
   habilitado para el notebook. Revoca el token que compartiste en el chat.
3. Monta Drive y ajusta `DATASET_PATH` a tu `master.jsonl` actual.
4. Ejecuta primero con `SMOKE_TEST=True`: 16 pares de train, 4 de validación y 2 pasos
   en fold 0. Usa una carpeta independiente y no genera resultados de CV.
5. Cambia a `SMOKE_TEST=False` y vuelve a ejecutar desde configuración.
   `RUN_FOLDS=[0,1,2,3,4]` ejecuta todo secuencialmente. También puedes elegir un fold
   por sesión conservando el mismo nombre de experimento.

No se publica automáticamente ningún modelo ni se envían datos a servicios de seguimiento.
Se descargan pesos de Hugging Face y se guardan resultados en tu Drive montado.

## División del archivo actual

```json
{"pair_id":"pair_000001","translation":{"es":"Texto español","pu":"Texto purépecha"},"group_id":"group_10"}
```

Se conserva **cada fila, su texto y el orden actual del archivo**, ya barajado previamente.
Se toman cinco bloques consecutivos, sin volver a barajar, con diferencia máxima de un par.
La semilla `3407` se utiliza únicamente para el entrenamiento.
**No se utiliza `group_id` ni la procedencia**: no hay estratificación, agrupación por
fuente ni deduplicación. Para 7,193 pares:

| Fold (índice) | Pares de train | Pares de validación | Ejemplos de train ↔ | Ejemplos de validación ↔ |
|---|---:|---:|---:|---:|
| 0 | 5,754 | 1,439 | 11,508 | 2,878 |
| 1 | 5,754 | 1,439 | 11,508 | 2,878 |
| 2 | 5,754 | 1,439 | 11,508 | 2,878 |
| 3 | 5,755 | 1,438 | 11,510 | 2,876 |
| 4 | 5,755 | 1,438 | 11,510 | 2,876 |

Posiciones del archivo (contadas desde 1): fold 0 = **1–1,439**; fold 1 =
**1,440–2,878**; fold 2 = **2,879–4,317**; fold 3 = **4,318–5,755**;
fold 4 = **5,756–7,193**.

El notebook utiliza el nombre de experimento `translategemma4b_qlora_cv5_template_v4`
para guardar el código corregido sin mezclarlo con resultados de versiones anteriores.
Esta versión guarda los tipos de PyTorch de la configuración de cuantización como
nombres de texto en `environment.json`; conserva los valores booleanos y numéricos.

Ambas direcciones se crean **después de la división** y permanecen juntas. Cada fila
es validación una vez y entrenamiento cuatro veces. El manifiesto guarda la asignación
y el SHA-256 del archivo que realmente se cargó de Drive.

La auditoría de duplicados usa NFC, espacios y minúsculas únicamente para comparar.
Conservar el archivo original permite que filas repetidas aparezcan a ambos lados de
train/validation, lo que puede producir métricas optimistas. El reporte no cambia los
folds ni detecta paráfrasis o relaciones entre fragmentos de un documento.

## Modelo, entrenamiento y evaluación

Cada fold carga de nuevo `google/translategemma-4b-it` con la **misma revisión SHA** y
crea un LoRA nuevo. Se verifica **NF4 de 4 bits con doble cuantización** y se adaptan
las capas de atención y MLP del lenguaje. El componente visual queda congelado.

| Ajuste inicial | Valor |
|---|---:|
| Rank / alpha / dropout | 8 / 16 / 0 |
| Learning rate / épocas | 1e-4 / 3 |
| Batch por GPU / acumulación | 1 / 16 |
| Contexto / máximo de tokens generados | 2048 / 1024 |
| Optimizador | AdamW de 8 bits |
| Checkpoints | Cada 100 pasos; últimos 2 por fold |

Son valores iniciales ajustables, no una configuración ya optimizada para el corpus.
Unsloth gestiona la precisión especial de Gemma 3 en T4; no se fuerza BF16. Se calcula
la pérdida solo sobre la respuesta. Se detiene ante traducciones vacías, tokens de
control en los datos, secuencias demasiado largas o métricas no finitas. No se truncan
ni eliminan ejemplos silenciosamente.

Se descarga la **plantilla original de Google en la revisión SHA fijada** y se extiende
solo su diccionario de idiomas con `pu` → `Purépecha`. Se comprueba previamente que
`pu` no esté ocupado. Si ya identifica otro idioma, se usa `x-purepecha`; si ambos están
ocupados, se detiene sin sobrescribir entradas. El código elegido se registra en la
configuración y en el adaptador. Es un identificador del proyecto, no una afirmación de
soporte lingüístico previo del modelo.

La descarga autenticada ocurre en Colab mediante `HF_TOKEN`; no se toma la plantilla
de un modelo derivado ni se sustituye por una plantilla genérica. Si cambia su estructura
y no se reconoce su diccionario, el experimento se detiene. Se guardan la plantilla
original, la extendida, su procedencia y sus hashes en `template/`.

Entrenamiento, evaluación e inferencia usan `apply_chat_template` con los mensajes
estructurados de TranslateGemma y la misma plantilla extendida. Las instrucciones,
los delimitadores y la estructura originales permanecen intactos para los idiomas
existentes. Se respeta también el tratamiento de espacios definido por la plantilla.
El tokenizer y processor se guardan con `chat_template.jinja` en cada adaptador para
poder recargarla. `translate.py` verifica su hash y utiliza el identificador guardado.
No se añaden tokens al vocabulario. La capacidad de traducir purépecha depende del
fine-tuning y debe evaluarse; extender la plantilla no garantiza mejoras de calidad.

Se registra pérdida de validación por época y se evalúa la última época prefijada,
sin early stopping ni selección del mejor checkpoint con el fold externo. Se generan
todas las traducciones de validación con greedy decoding y se calculan **chrF++ y BLEU
por separado para es→pu y pu→es**, con firmas SacreBLEU y conteo de límites de generación.
`summary.json` incluye media, desviación estándar muestral entre folds y métricas de
corpus sobre todas las predicciones fuera de entrenamiento (OOF).

Si eliges hiperparámetros utilizando estos resultados, esa selección también usa la
validación; una estimación final independiente requeriría datos reservados adicionales.
La revisión de traducciones por hablantes sigue siendo necesaria. La CV no crea un
único modelo final: posteriormente se puede entrenar otro adaptador sobre todos los pares.

## Resultados y reanudación

```text
MyDrive/purepechaLM-training/<experimento>/
  config.json                     # Configuración y SHA del modelo; sin secretos
  data/manifest.json              # Hash, tamaños y auditoría
  data/pairs.jsonl                # Todas las filas con índice y fold
  template/                      # Original de Google, extensión y metadatos con hashes
  fold_0/ … fold_4/
    split.json                    # Índices exactos de train y validación
    identity.json                 # Hash de configuración y código
    process.log                   # stdout/stderr de cada intento, incluidos fallos tempranos
    environment.json              # Versiones, GPU y cuantización
    requirements-freeze.txt
    checkpoints/                  # Adaptador, optimizador, scheduler y RNG
    adapter/                      # Adaptador final, tokenizer/processor y prompt
    predictions.partial.jsonl     # Progreso de generación
    predictions.jsonl
    metrics.json                  # Se escribe al completar entrenamiento y evaluación
  oof_predictions.jsonl
  summary.json
```

Tras una desconexión, ejecuta las celdas con el mismo archivo, configuración y nombre
de experimento. Se omiten folds completos y se reanudan los incompletos desde el último
checkpoint. Puede perderse el trabajo posterior al checkpoint. Las predicciones ya
guardadas se reutilizan. Los cambios de datos, código, configuración o versiones de
un fold incompleto se rechazan: restaura el entorno o utiliza otro experimento.

No se garantiza terminar cinco corridas en una sesión gratuita; mide duración y VRAM
con la prueba corta. La generación de traducciones puede consumir bastante tiempo.
Los checkpoints se escriben directamente en Drive para sobrevivir a un reinicio.

Si la sección 8 falla, comparte el error interno que aparece en sus últimas líneas.
La celda muestra stdout y stderr del proceso y los añade a `fold_N/process.log` en Drive.
Las barras de progreso se muestran y escriben como máximo cada 60 segundos, además
de su final. Ajusta `PROGRESS_EVERY_SECONDS` en la sección 8 (por ejemplo, 120 para
dos minutos). Las métricas, advertencias y errores siguen pasando sin este filtro.
Esto evita acumular una línea por ejemplo de evaluación y reduce escrituras a Drive;
no garantiza una sesión nocturna ni amplía los límites de Colab.
Un `CalledProcessError` con código 1 por sí solo no permite identificar la causa.
Para diagnosticar una ejecución del notebook anterior, puedes sustituir solo la celda
de ejecución de la sección 8 por la actual: no cambia el código ni la configuración
del entrenamiento y conserva el experimento existente.

## Desarrollo local

```powershell
python -m pip install pytest jinja2 sacrebleu==2.5.1
python scripts/build_notebook.py
python -m pytest -q
python scripts/cv_data.py RUTA_AL_MASTER_JSONL .local/folds
```

El generador incorpora los scripts fuente al notebook. Las pruebas de CPU cubren
división simétrica, conservación de filas, independencia de procedencia, direcciones,
duplicados, máscara de pérdida, cobertura de predicciones y sincronización del notebook.
También comprueban colisiones de códigos, conservación del formato de idiomas existentes
y persistencia de la plantilla extendida.
El entrenamiento real, las dependencias CUDA y la VRAM deben verificarse con la prueba
corta en Colab T4.

Fuentes: [notebook de Unsloth](https://github.com/unslothai/notebooks/blob/main/nb/Gemma3_(4B).ipynb),
[modelo de Google](https://huggingface.co/google/translategemma-4b-it),
[precisión de Gemma 3 en Unsloth](https://unsloth.ai/blog/gemma3),
[TRL 0.22.2](https://huggingface.co/docs/trl/v0.22.2/sft_trainer).
