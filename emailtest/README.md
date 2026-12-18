# Clasificación de correos

Lee los correos de la tabla `clf_emails` (SQLite) y los clasifica con uno o más modelos.
Usa `cuerpo_texto` como texto principal del correo.

## Antes de correr

1. Instala dependencias: `pip install -r requirements.txt`
2. Crea `.env` en la raíz (copia `.env.example`):
   - `CLF_DB_PATH`: ruta a `clf_emails.sqlite3` (por defecto, la raíz del repo)
   - `KEV_URL`: dirección del servicio Kev (por defecto `http://127.0.0.1:8009`)
3. Si vas a usar Kev, levanta el servicio en otra terminal:
   ```
   cd ~/Documents/work/kev
   python -m kev.serve --run jaredpalmer/kev-0.8b --device cpu --port 8009
   ```
   Espera a que diga `Uvicorn running on http://127.0.0.1:8009`.

## Cómo correrlo

```
python emailtest/email_classifier.py                      # Laya, 400 correos
python emailtest/email_classifier.py --n 20               # Laya, 20 correos
python emailtest/email_classifier.py --n 20 --modelos 2   # solo Kev
python emailtest/email_classifier.py --n 20 --modelos 1,2 # Laya y Kev a la vez
```

- `--n`: cuántos correos tomar (los primeros por `id`).
- `--modelos`: números separados por coma. `1` = Laya, `2` = Kev.
  Si no lo pones, se usa Laya y el script lo avisa.

## Salida

Se escribe en `emailtest/classified_emails.csv`.

- Un modelo: columnas normales (`categoria`, `probabilidad`, ...).
- Varios modelos: cada modelo tiene sus columnas con prefijo (`laya_categoria`, `kev_categoria`, ...).

## Umbrales

Las categorías, destinos y umbrales vienen de `categories.json`. Si la probabilidad
o el margen no llegan al umbral, el correo pasa a revisión manual. La regla es igual
para todos los modelos.

## Agregar otro modelo

1. Crea `emailtest/clasificadores/mi_modelo.py` con una clase que herede de `Clasificador`
   y que implemente `cargar()` y `predecir()`.
2. Regístrala en `REGISTRO` en `emailtest/clasificadores/__init__.py` con un número nuevo.
