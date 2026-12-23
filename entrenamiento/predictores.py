"""Predictores para la línea base y para los modelos entrenados.

Cada función devuelve una lista de etiquetas (strings), en el mismo orden que los textos de entrada.
"""

from collections import Counter
from pathlib import Path

from huggingface_hub import snapshot_download

from datos_unlu import INSTRUCCION

REPO_LAYA = "convaiinnovations/laya"
SUBCARPETA = "multilingual"  # checkpoint para español, el mismo que usa Router con lang="es"


def preparar_laya_base(carpeta):
    """Baja solo la subcarpeta multilingual de convaiinnovations/laya y devuelve su ruta."""
    print(f"[laya] descargando {REPO_LAYA}/{SUBCARPETA} ...", flush=True)
    base = Path(snapshot_download(REPO_LAYA, allow_patterns=[f"{SUBCARPETA}/*"], local_dir=carpeta))
    model_dir = base / SUBCARPETA
    from laya.agent import _fix_tokenizer_config

    _fix_tokenizer_config(str(model_dir))
    return str(model_dir)


def predecir_mayoria(train_labels, n):
    clase = Counter(train_labels).most_common(1)[0][0]
    return [clase] * n


def predecir_tfidf(train_textos, train_labels, test_textos):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(train_textos)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X, train_labels)
    return [str(x) for x in clf.predict(vec.transform(test_textos))]


def predecir_laya(model_dir, textos, labels):
    """Laya con las etiquetas como opciones. Sirve para el checkpoint base y para el fine-tuneado."""
    from laya import Router

    router = Router(models={"m": str(Path(model_dir).resolve())})
    preguntas = {
        "categoria": {
            "type": "choice",
            "instructions": INSTRUCCION,
            "criteria": {l: l for l in labels},
        }
    }
    preds = []
    for texto in textos:
        res = router.predict(texto, preguntas, model="m", lang="es")
        preds.append(str(res["answers"]["categoria"]["choice"]))
    return preds


def predecir_trainer(modelo_dir, textos, max_len=128):
    """Modelo de clasificación de Hugging Face guardado con save_pretrained."""
    import torch
    from transformers import pipeline

    clf = pipeline(
        "text-classification",
        model=str(modelo_dir),
        tokenizer=str(modelo_dir),
        device=0 if torch.cuda.is_available() else -1,
    )
    salida = clf(textos, truncation=True, max_length=max_len, batch_size=32)
    return [p["label"] for p in salida]
