"""Laya: medición pre y post fine-tune sobre consultas-unlu. Autocontenido, pensado para Kaggle.

Uso en Kaggle (GPU, internet activado):
    !pip install -q laya==0.4.8 scikit-learn
    !python kaggle_laya.py

Genera en resultados/:
    laya_pre_test.csv         predicciones del modelo sin entrenar
    laya_post_test.csv        predicciones después del fine-tune
    laya_comparacion_filas.csv  una fila por consulta, con la columna cambio
    laya_resumen.json         métricas pre y post, diferencia con IC95 y chequeo dinámico

El test (200 filas) nunca se usa para entrenar ni para elegir checkpoints.
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from sklearn.metrics import accuracy_score, f1_score

# ---- Configuración -------------------------------------------------------
REPO_DATOS = "jumafernandez/consultas-unlu"
REPO_LAYA = "convaiinnovations/laya"
SUBCARPETA = "multilingual"
TEXT_COL = "consulta"
LABEL_COL = "clase"
INSTRUCCION = "Classify the input into the correct category."

FILAS = 0            # 0 = todas las filas de train; smoke = 200
EPOCHS = 4
MICRO_BATCH = 8
GRAD_ACCUM = 8
DINAMICO_N = 50      # filas de test para el chequeo con etiquetas reducidas

MODELO = "laya"
BASE = Path("laya_base")
SALIDA = Path("salida_laya_ft")
RESULTADOS = Path("resultados")


# ---- Datos ---------------------------------------------------------------
def leer_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def descargar_datos():
    train = hf_hub_download(REPO_DATOS, "data/train.csv", repo_type="dataset")
    test = hf_hub_download(REPO_DATOS, "data/test.csv", repo_type="dataset")
    return train, test


def escribir_csv(path, filas, campos):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)


# ---- Modelo --------------------------------------------------------------
def preparar_base():
    base = Path(snapshot_download(REPO_LAYA, allow_patterns=[f"{SUBCARPETA}/*"], local_dir=str(BASE)))
    model_dir = base / SUBCARPETA
    from laya.agent import _fix_tokenizer_config

    _fix_tokenizer_config(str(model_dir))
    return str(model_dir)


def predecir(model_dir, textos, labels):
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


def entrenar(train_path, test_path, model_dir):
    from laya.train import TrainConfig, finetune

    data = train_path
    if FILAS:
        tmp = Path(tempfile.mkdtemp()) / "train_recorte.csv"
        filas = leer_csv(train_path)[:FILAS]
        escribir_csv(tmp, [{TEXT_COL: r[TEXT_COL], LABEL_COL: r[LABEL_COL]} for r in filas], [TEXT_COL, LABEL_COL])
        data = str(tmp)

    config = TrainConfig(
        epochs=EPOCHS,
        micro_batch=MICRO_BATCH,
        grad_accum=GRAD_ACCUM,
        text_column=TEXT_COL,
        label_column=LABEL_COL,
        eval_data=test_path,
    )
    resumen = finetune(data, model_dir, str(SALIDA), config=config)
    print("[laya] checkpoint guardado en", SALIDA, flush=True)
    return resumen


# ---- Métricas y CSV ------------------------------------------------------
def metricas(y, p, labels):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
    }


def veredicto(lo, hi):
    if lo > 0:
        return "mejora consistente"
    if hi < 0:
        return "empeora consistente"
    return "no concluyente (IC95 incluye 0)"


def comparar_bootstrap(y, pre, post, labels, n=2000, seed=0):
    y = np.asarray(y, dtype=object)
    a = np.asarray(pre, dtype=object)
    b = np.asarray(post, dtype=object)

    def f1(yy, pp):
        return f1_score(yy, pp, labels=labels, average="macro", zero_division=0)

    rng = np.random.default_rng(seed)
    d_acc, d_f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), size=len(y))
        d_acc.append(accuracy_score(y[i], b[i]) - accuracy_score(y[i], a[i]))
        d_f1.append(f1(y[i], b[i]) - f1(y[i], a[i]))
    lo_a, hi_a = np.percentile(d_acc, [2.5, 97.5])
    lo_f, hi_f = np.percentile(d_f1, [2.5, 97.5])
    return {
        "diff_accuracy": float(accuracy_score(y, b) - accuracy_score(y, a)),
        "ic95_accuracy": [float(lo_a), float(hi_a)],
        "veredicto_accuracy": veredicto(lo_a, hi_a),
        "diff_macro_f1": float(f1(y, b) - f1(y, a)),
        "ic95_macro_f1": [float(lo_f), float(hi_f)],
        "veredicto_macro_f1": veredicto(lo_f, hi_f),
    }


def filas_predicciones(test_rows, preds):
    out = []
    for i, (r, p) in enumerate(zip(test_rows, preds)):
        gold = r[LABEL_COL].strip()
        out.append({
            "indice": i,
            TEXT_COL: r[TEXT_COL],
            "clase_real": gold,
            "prediccion": p,
            "correcto": p == gold,
        })
    return out


def filas_comparacion(pre_rows, post_rows):
    out = []
    for a, b in zip(pre_rows, post_rows):
        if not a["correcto"] and b["correcto"]:
            cambio = "mejoró"
        elif a["correcto"] and not b["correcto"]:
            cambio = "empeoró"
        elif a["correcto"]:
            cambio = "sigue_bien"
        else:
            cambio = "sigue_mal"
        out.append({
            "indice": a["indice"],
            TEXT_COL: a[TEXT_COL],
            "clase_real": a["clase_real"],
            "pred_pre": a["prediccion"],
            "correcto_pre": a["correcto"],
            "pred_post": b["prediccion"],
            "correcto_post": b["correcto"],
            "cambio": cambio,
        })
    return out


def chequeo_dinamico(model_dir, textos, labels):
    quitada = labels[0]
    reducidas = labels[1:]
    preds = predecir(model_dir, textos[:DINAMICO_N], reducidas)
    return {
        "clase_quitada": quitada,
        "n": len(preds),
        "predicciones_con_clase_quitada": sum(p == quitada for p in preds),
        "predicciones_fuera_de_lista": sum(p not in reducidas for p in preds),
    }


# ---- Main ----------------------------------------------------------------
def main():
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    train_path, test_path = descargar_datos()
    train_rows = leer_csv(train_path)
    test_rows = leer_csv(test_path)
    labels = sorted({r[LABEL_COL].strip() for r in train_rows + test_rows if r[LABEL_COL].strip()})
    textos = [r[TEXT_COL] for r in test_rows]
    y = [r[LABEL_COL].strip() for r in test_rows]
    print(f"[datos] train={len(train_rows)} test={len(test_rows)} clases={len(labels)}", flush=True)

    model_dir = preparar_base()

    print("[laya] predicción PRE (sin entrenar)", flush=True)
    pre_preds = predecir(model_dir, textos, labels)
    pre_rows = filas_predicciones(test_rows, pre_preds)
    campos_pred = ["indice", TEXT_COL, "clase_real", "prediccion", "correcto"]
    escribir_csv(RESULTADOS / f"{MODELO}_pre_test.csv", pre_rows, campos_pred)

    print("[laya] entrenando", flush=True)
    entrenar(train_path, test_path, model_dir)

    print("[laya] predicción POST (mismo test y etiquetas)", flush=True)
    post_preds = predecir(SALIDA, textos, labels)
    post_rows = filas_predicciones(test_rows, post_preds)
    escribir_csv(RESULTADOS / f"{MODELO}_post_test.csv", post_rows, campos_pred)

    comp_rows = filas_comparacion(pre_rows, post_rows)
    campos_comp = ["indice", TEXT_COL, "clase_real", "pred_pre", "correcto_pre",
                   "pred_post", "correcto_post", "cambio"]
    escribir_csv(RESULTADOS / f"{MODELO}_comparacion_filas.csv", comp_rows, campos_comp)

    print("[laya] chequeo dinámico (una etiqueta quitada)", flush=True)
    dinamico = chequeo_dinamico(SALIDA, textos, labels)

    resumen = {
        "modelo": MODELO,
        "n_test": len(y),
        "n_clases": len(labels),
        "pre": metricas(y, pre_preds, labels),
        "post": metricas(y, post_preds, labels),
        "predicciones_invalidas": {
            "pre": sum(p not in labels for p in pre_preds),
            "post": sum(p not in labels for p in post_preds),
        },
        "comparacion": comparar_bootstrap(y, pre_preds, post_preds, labels),
        "cambios": {c: sum(r["cambio"] == c for r in comp_rows)
                    for c in ["mejoró", "empeoró", "sigue_bien", "sigue_mal"]},
        "dinamico": dinamico,
    }
    with open(RESULTADOS / f"{MODELO}_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(json.dumps(resumen, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
