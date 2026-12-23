"""Dataset jumafernandez/consultas-unlu (config default: train 800 + test 200).

Columnas usadas: `consulta` (texto) y `clase` (etiqueta). Las demás columnas se ignoran.
"""

import csv

from huggingface_hub import hf_hub_download

REPO = "jumafernandez/consultas-unlu"
TEXT_COL = "consulta"
LABEL_COL = "clase"
INSTRUCCION = "Classify the input into the correct category."


def rutas(cache_dir=None):
    """Devuelve (ruta_train_csv, ruta_test_csv), descargadas a la caché de Hugging Face."""
    train = hf_hub_download(REPO, "data/train.csv", repo_type="dataset", cache_dir=cache_dir)
    test = hf_hub_download(REPO, "data/test.csv", repo_type="dataset", cache_dir=cache_dir)
    return train, test


def leer_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cargar(cache_dir=None):
    """Dict con rutas, filas de train y test, y las etiquetas (unión de train y test, ordenadas)."""
    train_path, test_path = rutas(cache_dir)
    train = leer_csv(train_path)
    test = leer_csv(test_path)
    labels = sorted({r[LABEL_COL].strip() for r in train + test if r[LABEL_COL].strip()})
    return {
        "train_path": train_path,
        "test_path": test_path,
        "train": train,
        "test": test,
        "labels": labels,
    }
