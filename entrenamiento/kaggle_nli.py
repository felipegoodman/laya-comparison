"""NLI / zero-shot: medición pre y post fine-tune sobre consultas-unlu. Autocontenido, pensado para Kaggle.

Sirve para cualquier checkpoint NLI de Hugging Face (mDeBERTa-v3 XNLI, BETO XNLI,
XLM-R XNLI, Selectra zero-shot, ModernBERT zero-shot). Por defecto usa
MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7.

La cabeza NLI no se reemplaza: el modelo sigue recibiendo candidate_labels en cada llamada.
El train convierte cada fila (texto, clase) en pares premisa-hipótesis.

Uso en Kaggle (GPU, internet activado):
    !pip install -q "transformers>=4.46" accelerate scikit-learn sentencepiece protobuf
    !python kaggle_nli.py

Genera en resultados/:
    nli_pre_test.csv              predicciones del modelo sin entrenar
    nli_post_test.csv             predicciones después del fine-tune
    nli_comparacion_filas.csv     una fila por consulta, con la columna cambio
    nli_resumen.json              métricas pre y post, diferencia con IC95 y chequeo dinámico

El test (200 filas) nunca se usa para entrenar ni para elegir checkpoints.
La validación interna sale de train (VAL_FRAC).
"""

import csv
import gc
import inspect
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

# ---- Configuración -------------------------------------------------------
REPO_DATOS = "jumafernandez/consultas-unlu"
REPO_NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
TEXT_COL = "consulta"
LABEL_COL = "clase"
# Misma plantilla en train y en inferencia. El {} se reemplaza por el nombre de clase.
HYPOTHESIS_TEMPLATE = "Esta consulta trata de {}."

FILAS = 0            # 0 = todas las filas de train; smoke = 200
EPOCHS = 3
BATCH = 8
GRAD_ACCUM = 2
LR = 2e-5
MAX_LEN = 256
N_NEGATIVOS = 3      # negativos por fila; 0 = todas las demás clases
VAL_FRAC = 0.1       # validación interna sacada de train
SEED = 0
DINAMICO_N = 50      # filas de test para el chequeo con etiquetas reducidas
# mDeBERTa-v3 no es estable en fp16. Dejar False salvo que el checkpoint lo soporte.
FP16 = False

MODELO = "nli"
SALIDA = Path("salida_nli")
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


def dividir_train(train_rows):
    rows = list(train_rows)
    if FILAS:
        rows = rows[:FILAS]
    random.Random(SEED).shuffle(rows)
    n_val = max(1, int(len(rows) * VAL_FRAC))
    return rows[n_val:], rows[:n_val]


# ---- NLI -----------------------------------------------------------------
def mapa_nli(model):
    """Lee id2label del checkpoint. No asume el orden de entailment / contradiction."""
    raw = {int(k): str(v).strip().lower() for k, v in model.config.id2label.items()}
    label2id = {nombre: idx for idx, nombre in raw.items()}
    if "entailment" not in label2id:
        raise SystemExit(
            f"El checkpoint no parece NLI: falta la clase entailment. id2label={model.config.id2label}"
        )
    if "contradiction" in label2id:
        negativo = label2id["contradiction"]
    elif "not_entailment" in label2id:
        negativo = label2id["not_entailment"]
    elif "non_entailment" in label2id:
        negativo = label2id["non_entailment"]
    else:
        raise SystemExit(
            "El checkpoint no parece NLI: falta contradiction o not_entailment. "
            f"id2label={model.config.id2label}"
        )
    return label2id["entailment"], negativo, raw


def pares_nli(rows, labels, id_pos, id_neg, rng):
    """1 par entailment (clase correcta) + N negativos (otras clases)."""
    premisas, hipotesis, y = [], [], []
    for r in rows:
        texto = r[TEXT_COL]
        gold = r[LABEL_COL].strip()
        premisas.append(texto)
        hipotesis.append(HYPOTHESIS_TEMPLATE.format(gold))
        y.append(id_pos)
        otras = [l for l in labels if l != gold]
        if not otras:
            continue
        k = len(otras) if N_NEGATIVOS == 0 else min(N_NEGATIVOS, len(otras))
        for neg in rng.sample(otras, k):
            premisas.append(texto)
            hipotesis.append(HYPOTHESIS_TEMPLATE.format(neg))
            y.append(id_neg)
    return premisas, hipotesis, y


class ParesNLI(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def tokenizar_pares(tok, premisas, hipotesis):
    return tok(
        premisas,
        hipotesis,
        truncation=True,
        max_length=MAX_LEN,
        padding=False,
    )


def dispositivo():
    return 0 if torch.cuda.is_available() else -1


def liberar():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cargar_nli(origen):
    tok = AutoTokenizer.from_pretrained(origen)
    model = AutoModelForSequenceClassification.from_pretrained(origen)
    model.float()
    return tok, model


# ---- Modelo --------------------------------------------------------------
def predecir(origen, textos, labels):
    clf = pipeline(
        "zero-shot-classification",
        model=origen,
        tokenizer=origen,
        device=dispositivo(),
    )
    clf.model.float()
    salidas = clf(
        textos,
        candidate_labels=labels,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        multi_label=False,
        batch_size=BATCH,
    )
    if isinstance(salidas, dict):
        salidas = [salidas]
    preds = [str(s["labels"][0]) for s in salidas]
    del clf
    liberar()
    return preds


def metricas_nli(pred):
    preds = np.argmax(pred.predictions, axis=-1)
    return {"accuracy": float(accuracy_score(pred.label_ids, preds))}


def argumentos_train(n_train):
    pasos = max(1, (n_train // max(1, BATCH * GRAD_ACCUM)) * EPOCHS)
    kwargs = dict(
        output_dir=str(SALIDA / "checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH * 2,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_steps=max(1, int(0.06 * pasos)),
        weight_decay=0.01,
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        report_to="none",
        fp16=bool(FP16 and torch.cuda.is_available()),
        seed=SEED,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def crear_trainer(model, tok, targs, train_ds, val_ds):
    kwargs = dict(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metricas_nli,
    )
    params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in params:
        kwargs["processing_class"] = tok
    else:
        kwargs["tokenizer"] = tok
    return Trainer(**kwargs)


def entrenar(train_rows, val_rows, labels):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tok, model = cargar_nli(REPO_NLI)
    id_pos, id_neg, raw = mapa_nli(model)
    print(f"[nli] id2label={raw} entailment={id_pos} negativo={id_neg}", flush=True)

    rng_train = random.Random(SEED)
    rng_val = random.Random(SEED + 1)
    tr_p, tr_h, tr_y = pares_nli(train_rows, labels, id_pos, id_neg, rng_train)
    va_p, va_h, va_y = pares_nli(val_rows, labels, id_pos, id_neg, rng_val)
    print(f"[nli] pares train={len(tr_y)} val={len(va_y)}", flush=True)

    train_ds = ParesNLI(tokenizar_pares(tok, tr_p, tr_h), tr_y)
    val_ds = ParesNLI(tokenizar_pares(tok, va_p, va_h), va_y)
    trainer = crear_trainer(model, tok, argumentos_train(len(train_ds)), train_ds, val_ds)

    print("[nli] entrenando", flush=True)
    trainer.train()
    print("[nli] validación interna:", trainer.evaluate(), flush=True)

    trainer.save_model(str(SALIDA))
    tok.save_pretrained(str(SALIDA))
    print(f"[nli] checkpoint guardado en {SALIDA}", flush=True)
    del trainer, model, tok
    liberar()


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


def chequeo_dinamico(origen, textos, labels):
    quitada = labels[0]
    reducidas = labels[1:]
    preds = predecir(origen, textos[:DINAMICO_N], reducidas)
    return {
        "clase_quitada": quitada,
        "n": len(preds),
        "predicciones_con_clase_quitada": sum(p == quitada for p in preds),
        "predicciones_fuera_de_lista": sum(p not in reducidas for p in preds),
    }


# ---- Main ----------------------------------------------------------------
def main():
    if "{}" not in HYPOTHESIS_TEMPLATE:
        raise SystemExit("HYPOTHESIS_TEMPLATE tiene que contener {}")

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

    tok, model = cargar_nli(REPO_NLI)
    _, _, raw = mapa_nli(model)
    print(f"[nli] checkpoint={REPO_NLI} id2label={raw}", flush=True)
    del tok, model
    liberar()

    print("[nli] predicción PRE (sin entrenar)", flush=True)
    pre_preds = predecir(REPO_NLI, textos, labels)
    pre_rows = filas_predicciones(test_rows, pre_preds)
    campos_pred = ["indice", TEXT_COL, "clase_real", "prediccion", "correcto"]
    escribir_csv(RESULTADOS / f"{MODELO}_pre_test.csv", pre_rows, campos_pred)

    entrenar(train_rows, val_rows, labels)

    print("[nli] predicción POST (mismo test y etiquetas)", flush=True)
    post_preds = predecir(str(SALIDA), textos, labels)
    post_rows = filas_predicciones(test_rows, post_preds)
    escribir_csv(RESULTADOS / f"{MODELO}_post_test.csv", post_rows, campos_pred)

    comp_rows = filas_comparacion(pre_rows, post_rows)
    campos_comp = ["indice", TEXT_COL, "clase_real", "pred_pre", "correcto_pre",
                   "pred_post", "correcto_post", "cambio"]
    escribir_csv(RESULTADOS / f"{MODELO}_comparacion_filas.csv", comp_rows, campos_comp)

    print("[nli] chequeo dinámico (una etiqueta quitada)", flush=True)
    dinamico = chequeo_dinamico(str(SALIDA), textos, labels)

    resumen = {
        "modelo": MODELO,
        "checkpoint": REPO_NLI,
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
