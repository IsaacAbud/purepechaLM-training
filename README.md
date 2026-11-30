# Purépecha-LM: TranslateGemma 4B + QLoRA + train/test 90/10

El [notebook](nb/Gemma3_(4B).ipynb) entrena **un adaptador bidireccional español ↔
purépecha** en Colab T4. Usa los primeros 90% de registros para entrenamiento
y reserva el último 10% para evaluar traducciones con BLEU y chrF++.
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

Se conserva **cada fila, su texto y el orden actual del archivo**, ya barajado previamente.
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
cuantización**. Se adaptan las capas de atención y MLP del lenguaje; la parte visual
permanece congelada. La pérdida solo supervisa la respuesta.

| Ajuste inicial | Valor |
|---|---:|
| Rank / alpha / dropout | 8 / 16 / 0 |
| Learning rate / épocas | 1e-4 / 3 |
| Batch por GPU / acumulación | 1 / 16 |
| Contexto / máximo de tokens generados | 2048 / 1024 |
| Optimizador | AdamW de 8 bits |
| Checkpoints | Cada 100 pasos; últimos 2 |

Son parámetros iniciales ajustables. Unsloth gestiona la precisión de Gemma 3 en T4;
no se fuerza BF16. Traducciones vacías, tokens de control, secuencias demasiado largas
y métricas no finitas detienen la ejecución; no se truncan ejemplos silenciosamente.

Se conserva la plantilla original de Google en la revisión fijada y solo se añade
`pu` → `Purépecha` a su diccionario de idiomas. Si `pu` ya está ocupado, se usa
`x-purepecha`; si ambos lo están, se detiene. Entrenamiento e inferencia utilizan
`apply_chat_template` con esa misma plantilla, guardada con el adaptador junto con
sus metadatos y hashes. No se añaden tokens al vocabulario. El identificador es del
proyecto y no implica soporte previo del modelo para purépecha.

**No se usa el test para validación por época, early stopping ni selección de checkpoints.**
Tras las tres épocas prefijadas se guardan el adaptador final y sus traducciones del
test con greedy decoding. Se calculan **BLEU y chrF++ de corpus por separado para
es→pu y pu→es**, con firmas SacreBLEU y conteo de traducciones que alcanzan el límite
de tokens. `summary.json` verifica la cobertura completa del test y publica los resultados.
El adaptador final puede usarse directamente.

Cambiar hiperparámetros a partir de esas métricas convierte el test en datos de desarrollo.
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
MyDrive/purepechaLM-training/translategemma4b_qlora_holdout90_10_v1/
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
    adapter/                      # Adaptador final, tokenizer/processor y plantilla
    predictions.partial.jsonl     # Traducciones recuperables tras una interrupción
    predictions.jsonl             # Test completo en ambas direcciones
    metrics.json                  # Se escribe solo al completar todo el proceso
  summary.json
```

Tras una desconexión, ejecuta las celdas con el mismo archivo, configuración y nombre
de experimento. Se reanuda el último checkpoint y se reutilizan las predicciones ya
guardadas; puede perderse el trabajo posterior al checkpoint. Un experimento completo
se omite. Los cambios de datos, código, configuración o versiones se rechazan para
evitar mezclar resultados. La carpeta nueva mantiene separados los antiguos folds.

Si falla la sección 8, su error incluye las últimas líneas y la ruta de `run/process.log`.
El código de salida por sí solo no permite diagnosticar la causa.

## Desarrollo local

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
