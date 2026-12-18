# Clasificación de correos

Lee los correos de la tabla `clf_emails` (SQLite) y los clasifica con uno o más modelos.
Usa `cuerpo_texto` como texto principal del correo.

## Antes de correr

1. Instala dependencias: `pip install -r requirements.txt`
2. Crea `.env` en la raíz (copia `.env.example`):
  - `CLF_DB_PATH`: ruta a `clf_emails.sqlite3` (por defecto, la raíz del repo)
  - `KEV_URL`: dirección del servicio Kev (por defecto `http://127.0.0.1:8009`)
3. Solo si vas a usar Kev (modelo 2), levanta el servicio en otra terminal:
  ```
   cd ~/Documents/work/kev
   python -m kev.serve --run jaredpalmer/kev-0.8b --device cpu --port 8009
  ```
   Espera a que diga `Uvicorn running on http://127.0.0.1:8009`.



## Modelos

Cada modelo tiene un número. Ese número es el que va en `--modelos`.


| Nº  | Nombre (columnas CSV) | Modelo                                                      | Tipo                                            | Licencia   | Notas                                              |
| --- | --------------------- | ----------------------------------------------------------- | ----------------------------------------------- | ---------- | -------------------------------------------------- |
| 1   | `laya`                | `convaiinnovations/laya` (checkpoint multilingüe)           | Clasificador Laya, dentro del script            | Apache 2.0 | **Default**. Si no pones `--modelos`, se usa este. |
| 2   | `kev`                 | `jaredpalmer/kev-0.8b`                                      | Servicio aparte por HTTP (`KEV_URL`)            | Apache 2.0 | Requiere `kev.serve` corriendo antes.              |
| 3   | `bert_xnli`           | `Recognai/bert-base-spanish-wwm-cased-xnli`                 | Zero-shot NLI, español (BETO, ~110M parámetros) | MIT        |                                                    |
| 4   | `selectra_small`      | `Recognai/zeroshot_selectra_small`                          | Zero-shot NLI, español (~22M parámetros)        | Apache 2.0 | Más liviano.                                       |
| 5   | `selectra_medium`     | `Recognai/zeroshot_selectra_medium`                         | Zero-shot NLI, español (~41M parámetros)        | Apache 2.0 |                                                    |
| 6   | `xlmr_xnli`           | `joeddav/xlm-roberta-large-xnli`                            | Zero-shot NLI, multilingüe (XLM-RoBERTa large)  | MIT        | **Lento**. Necesita `sentencepiece` y `protobuf`.  |
| 7   | `mdeberta_xnli`       | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | Zero-shot NLI, multilingüe (mDeBERTa-v3)        | MIT        | **Lento**.                                         |
| 8   | `horizon_small`       | `Horizon-Labs/multilingual-zeroshot-small`                  | Zero-shot NLI, multilingüe (ModernBERT)         | Apache 2.0 | **Lento**.                                         |


Qué quiere decir cada tipo:

- **Laya (1)** y **zero-shot (3–8)** corren dentro del mismo proceso de Python, en CPU.
La primera vez bajan sus pesos de Hugging Face a `~/.cache/huggingface/hub/`; las siguientes
corridas usan esa caché.
- **Kev (2)** corre como servicio aparte. El script solo le envía peticiones a `KEV_URL`.
- **Zero-shot (3–8)**: cada categoría de `categories.json` se convierte en una hipótesis
("El contenido de este correo corresponde a *…*") y el modelo puntúa cada una. Por eso tardan
más que Laya y Kev.



## Cómo correrlo

```
# Laya (modelo 1), 400 correos por defecto
python emailtest/email_classifier.py

# Laya, 20 correos
python emailtest/email_classifier.py --n 20

# Solo Kev (necesita kev.serve arriba)
python emailtest/email_classifier.py --n 20 --modelos 2

# Laya y Kev a la vez
python emailtest/email_classifier.py --n 20 --modelos 1,2

# Solo zero-shot en español (sin Kev)
python emailtest/email_classifier.py --n 20 --modelos 3,4,5

# Un zero-shot multilingüe (lento)
python emailtest/email_classifier.py --n 10 --modelos 7
```

- `--n`: cuántos correos tomar (los primeros por `id`).
- `--modelos`: números separados por coma, por ejemplo `1,3,4`. Si no lo pones, se usa Laya (1).

Mientras corre, el script imprime el avance por modelo:

```
Cargando selectra_small (si el modelo no está en caché, se descarga de Hugging Face)...
selectra_small cargado en 5.8s
Correos a clasificar: 10
[selectra_small] clasificando 10 correos...
[selectra_small] 10/10 correos (12.4s)
[selectra_small] terminado: 10 correos en 12.4s
```



## Primera vez y descargas

- La primera vez que usas un modelo, `transformers` o `laya` lo bajan de Hugging Face
(verás barras de descarga). Las siguientes veces usan la caché.
- Para trabajar sin red después de la primera descarga:
  ```
  HF_HUB_OFFLINE=1 python emailtest/email_classifier.py --n 20 --modelos 3,4,5
  ```
- El script fuerza IPv4 al resolver nombres. En algunas redes, Python se queda colgado al
conectar por IPv6 con Hugging Face; ese parche evita el cuelgue.
- Los modelos 6, 7 y 8 son los pesados. El 6 (XLM-RoBERTa large) baja unos 2.2 GB. Todos corren
en CPU, así que tardan más que Laya y Kev.



## Salida

Se escribe en `emailtest/classified_emails_<fecha y hora de fin>.csv`, por ejemplo `classified_emails_2026-12-18_13-30-05.csv`.

Por cada correo se guardan `id`, `from`, `subject` y, por cada modelo:

- `categoria`: lo que eligió el modelo.
- `probabilidad`: su probabilidad para esa categoría.
- `segundos`: tiempo que tardó en responder.
- Un modelo: `categoria`, `probabilidad`, `segundos`.
- Varios modelos: con prefijo (`laya_categoria`, `bert_xnli_probabilidad`, `selectra_small_segundos`, ...).



## Umbrales

El CSV no aplica umbrales: guarda la elección del modelo tal cual. Las descripciones
de las categorías vienen de `categories.json`. Existen umbrales en algunas categorias pero no se aplica niguno,

## Agregar otro modelo

1. Crea `emailtest/clasificadores/mi_modelo.py` con una clase que herede de `Clasificador`
  y que implemente `cargar()` y `predecir()`. Para zero-shot, hereda de `ZeroShotClasificador`
   en `zeroshot_clf.py` y solo define `nombre` y `modelo_hf`.
2. Regístrala en `REGISTRO` en `emailtest/clasificadores/__init__.py` con un número nuevo.

