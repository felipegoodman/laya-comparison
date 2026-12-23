"""GLiNER2.5-multi-Decide: medición pre y post fine-tune sobre consultas-unlu. Autocontenido, pensado para Kaggle.

Uso en Kaggle (GPU, internet activado):
    !pip install -q "gliner2[train]" scikit-learn
    !python kaggle_gliner.py

Genera en resultados/:
    gliner_pre_test.csv           predicciones del modelo sin entrenar
    gliner_post_test.csv          predicciones después del fine-tune
    gliner_comparacion_filas.csv  una fila por consulta, con la columna cambio
    gliner_resumen.json           métricas pre y post, diferencia con IC95 y chequeo dinámico

El test (200 filas) nunca se usa para entrenar ni para elegir checkpoints.
La validación interna sale de train (VAL_FRAC).
"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from gliner2 import AutoExtractor
from gliner2.training.data import TrainingDataset
from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score

# ---- Configuración -------------------------------------------------------
REPO_DATOS = "jumafernandez/consultas-unlu"
REPO_GLINER = "fastino/GLiNER2.5-multi-Decide"
TEXT_COL = "consulta"
LABEL_COL = "clase"
TASK = "clase"

FILAS = 0            # 0 = todas las filas de train; smoke = 200
EPOCHS = 3
BATCH = 8
ENCODER_LR = 1e-5
TASK_LR = 5e-4
VAL_FRAC = 0.1       # validación interna sacada de train
SEED = 0
DINAMICO_N = 50      # filas de test para el chequeo con etiquetas reducidas

MODELO = "gliner"
SALIDA = Path("salida_gliner")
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


def escribir_jsonl(path, rows, labels):
    """Formato de entrenamiento de GLiNER2: una clasificación por fila, con true_label."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            fila = {
                "input": r[TEXT_COL],
                "output": {
                    "classifications": [{
                        "task": TASK,
                        "labels": labels,
                        "true_label": [r[LABEL_COL].strip()],
                    }]
                },
            }
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")


def dividir_train(train_rows):
    rows = list(train_rows)
    if FILAS:
        rows = rows[:FILAS]
    random.Random(SEED).shuffle(rows)
    n_val = max(1, int(len(rows) * VAL_FRAC))
    return rows[n_val:], rows[:n_val]


# ---- Modelo --------------------------------------------------------------
def predecir(model, textos, labels):
    preds = []
    for texto in textos:
        out = model.classify_text(texto, {TASK: labels})
        valor = out.get(TASK)
        if isinstance(valor, list):
            valor = valor[0] if valor else ""
        preds.append(str(valor) if valor is not None else "")
    return preds


def cargar_entrenado(model_en_memoria):
    for nombre in ("best", "final"):
        ruta = SALIDA / nombre
        if ruta.exists():
            print(f"[gliner] cargando checkpoint {ruta}", flush=True)
            return AutoExtractor.from_pretrained(str(ruta))
    print("[gliner] AVISO: no hay carpeta best ni final; uso el modelo en memoria", flush=True)
    return model_en_memoria


def entrenar(model, train_rows, val_rows, labels):
    SALIDA.mkdir(parents=True, exist_ok=True)
    train_jsonl = SALIDA / "train_gliner.jsonl"
    val_jsonl = SALIDA / "val_gliner.jsonl"
    escribir_jsonl(train_jsonl, train_rows, labels)
    escribir_jsonl(val_jsonl, val_rows, labels)
    TrainingDataset.load(str(train_jsonl)).validate(raise_on_error=True)

    config = TrainingConfig(
        output_dir=str(SALIDA),
        num_epochs=EPOCHS,
        batch_size=BATCH,
        encoder_lr=ENCODER_LR,
        task_lr=TASK_LR,
        eval_strategy="epoch",
        save_best=True,
        fp16=torch.cuda.is_available(),
    )
    trainer = ExtractorTrainer(model, config)
    trainer.train(train_data=str(train_jsonl), eval_data=str(val_jsonl))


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


def chequeo_dinamico(model, textos, labels):
    quitada = labels[0]
    reducidas = labels[1:]
    preds = predecir(model, textos[:DINAMICO_N], reducidas)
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
    train_rows_all = leer_csv(train_path)
    test_rows = leer_csv(test_path)
    labels = sorted({r[LABEL_COL].strip() for r in train_rows_all + test_rows if r[LABEL_COL].strip()})
    textos = [r[TEXT_COL] for r in test_rows]
    y = [r[LABEL_COL].strip() for r in test_rows]
    train_rows, val_rows = dividir_train(train_rows_all)
    print(f"[datos] entrenamiento={len(train_rows)} validación={len(val_rows)} "
          f"test={len(test_rows)} clases={len(labels)}", flush=True)

    model = AutoExtractor.from_pretrained(REPO_GLINER)

    print("[gliner] predicción PRE (sin entrenar)", flush=True)
    pre_preds = predecir(model, textos, labels)
    pre_rows = filas_predicciones(test_rows, pre_preds)
    campos_pred = ["indice", TEXT_COL, "clase_real", "prediccion", "correcto"]
    escribir_csv(RESULTADOS / f"{MODELO}_pre_test.csv", pre_rows, campos_pred)

    print("[gliner] entrenando", flush=True)
    entrenar(model, train_rows, val_rows, labels)
    tuned = cargar_entrenado(model)

    print("[gliner] predicción POST (mismo test y etiquetas)", flush=True)
    post_preds = predecir(tuned, textos, labels)
    post_rows = filas_predicciones(test_rows, post_preds)
    escribir_csv(RESULTADOS / f"{MODELO}_post_test.csv", post_rows, campos_pred)

    comp_rows = filas_comparacion(pre_rows, post_rows)
    campos_comp = ["indice", TEXT_COL, "clase_real", "pred_pre", "correcto_pre",
                   "pred_post", "correcto_post", "cambio"]
    escribir_csv(RESULTADOS / f"{MODELO}_comparacion_filas.csv", comp_rows, campos_comp)

    print("[gliner] chequeo dinámico (una etiqueta quitada)", flush=True)
    dinamico = chequeo_dinamico(tuned, textos, labels)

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
