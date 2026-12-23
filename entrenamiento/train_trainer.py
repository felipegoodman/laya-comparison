"""Fine-tune genérico con `transformers.Trainer` sobre consultas-unlu.

Sirve para cualquier modelo de clasificación de Hugging Face que cargue con
AutoModelForSequenceClassification (BETO, XLM-RoBERTa, mDeBERTa, SELECTRA...).

Flujo:
  1. Entrena con train.csv (10% interno para validación y elegir la mejor época).
  2. Guarda el mejor modelo en <salida>/modelo (por defecto salida_trainer/modelo).
  3. Predice el test.csv (200 filas, nunca usado en entrenamiento).
  4. Compara con baseline_preds.json (corre baseline.py ANTES) e imprime el veredicto.

Uso en Kaggle (GPU, con internet activado):
    !pip install -q "transformers>=4.46" datasets accelerate scikit-learn
    !python baseline.py --laya          # una vez, antes de entrenar
    !python train_trainer.py --epochs 3 # entrenamiento real (800 filas)

Smoke test rápido: añade --filas 200.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datos_unlu import LABEL_COL, TEXT_COL, cargar  # noqa: E402
from metricas import evaluar_modelo  # noqa: E402
from predictores import predecir_trainer  # noqa: E402


def metricas_validacion(pred):
    preds = np.argmax(pred.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(pred.label_ids, preds),
        "macro_f1": f1_score(pred.label_ids, preds, average="macro", zero_division=0),
    }


def main():
    p = argparse.ArgumentParser(description="Fine-tune con transformers.Trainer + evaluación en test")
    p.add_argument("--model", default="dccuchile/bert-base-spanish-wwm-cased")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--filas", type=int, default=0, help="0 = todas las filas de train (smoke test: 200)")
    p.add_argument("--salida", default="salida_trainer")
    p.add_argument("--resultados", default="resultados")
    args = p.parse_args()

    out = Path(args.salida)
    datos = cargar()
    labels = datos["labels"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"[datos] train={len(datos['train'])} test={len(datos['test'])} clases={len(labels)}", flush=True)

    ds = load_dataset("csv", data_files={"train": datos["train_path"]})["train"]
    if args.filas:
        ds = ds.select(range(min(args.filas, len(ds))))
    columnas = ds.column_names
    ds = ds.map(
        lambda b: {
            "text": b[TEXT_COL],
            "label": [label2id[x.strip()] for x in b[LABEL_COL]],
        },
        batched=True,
        remove_columns=columnas,
    )
    split = ds.train_test_split(test_size=0.1, seed=0)
    train_ds, val_ds = split["train"], split["test"]
    print(f"[datos] entrenamiento={len(train_ds)} validación={len(val_ds)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)

    def tokenizar(b):
        return tok(b["text"], truncation=True, max_length=args.max_len)

    train_ds = train_ds.map(tokenizar, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenizar, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # la cabeza de clasificación es nueva
    )

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=10,
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=0,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        processing_class=tok,
        compute_metrics=metricas_validacion,
    )

    print("[trainer] entrenando ...", flush=True)
    resultado = trainer.train()
    print(f"[trainer] training_loss={resultado.training_loss}", flush=True)
    logs = [l for l in trainer.state.log_history if "loss" in l]
    if logs:
        print(f"[trainer] loss primer log={logs[0]['loss']:.4f} último log={logs[-1]['loss']:.4f}", flush=True)
    print("[trainer] validación interna:", trainer.evaluate(), flush=True)

    modelo_dir = out / "modelo"
    trainer.save_model(str(modelo_dir))
    tok.save_pretrained(str(modelo_dir))
    print(f"[trainer] modelo guardado en {modelo_dir}", flush=True)

    print("[trainer] prediciendo test (200 filas no vistas en entrenamiento) ...", flush=True)
    textos_test = [r[TEXT_COL] for r in datos["test"]]
    y_test = [r[LABEL_COL].strip() for r in datos["test"]]
    preds = predecir_trainer(modelo_dir, textos_test, max_len=args.max_len)
    evaluar_modelo("trainer_ft", preds, y_test, labels, args.resultados)
    print("\n[trainer] OK: entrenó, guardó, recargó y evaluó sobre test.", flush=True)


if __name__ == "__main__":
    main()
