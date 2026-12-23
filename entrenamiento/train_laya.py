"""Fine-tune de Laya con `laya.train.finetune` sobre consultas-unlu, y evaluación en test.

Flujo:
  1. Baja el checkpoint base (subcarpeta multilingual) y entrena con train.csv.
     Laya reserva ~10% (máx. 400) para calibrar temperaturas.
  2. Guarda el checkpoint en --salida.
  3. Predice el test.csv (200 filas, nunca usado en entrenamiento) con Router.
  4. Compara con baseline_preds.json (corre baseline.py ANTES) e imprime el veredicto.

Uso en Kaggle (GPU, con internet activado):
    !pip install -q laya==0.4.8 scikit-learn
    !python baseline.py --laya          # una vez, antes de entrenar
    !python train_laya.py --epochs 4    # entrenamiento real (800 filas)

Smoke test rápido: añade --filas 200.
"""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datos_unlu import LABEL_COL, TEXT_COL, cargar, leer_csv  # noqa: E402
from metricas import evaluar_modelo  # noqa: E402
from predictores import predecir_laya, preparar_laya_base  # noqa: E402


def recortar(path, n, carpeta):
    """Escribe un CSV con solo las primeras n filas (solo columnas de texto y etiqueta)."""
    filas = leer_csv(path)[:n]
    destino = Path(carpeta) / "train_recorte.csv"
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[TEXT_COL, LABEL_COL])
        w.writeheader()
        for r in filas:
            w.writerow({TEXT_COL: r[TEXT_COL], LABEL_COL: r[LABEL_COL]})
    return str(destino)


def main():
    p = argparse.ArgumentParser(description="Fine-tune de Laya con consultas-unlu + evaluación en test")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--filas", type=int, default=0, help="0 = todas las filas de train (smoke test: 200)")
    p.add_argument("--salida", default="salida_laya_ft", help="carpeta donde se guarda el checkpoint")
    p.add_argument("--base", default="laya_base", help="carpeta donde se baja el checkpoint base")
    p.add_argument("--resultados", default="resultados")
    args = p.parse_args()

    from laya.train import TrainConfig, finetune

    datos = cargar()
    labels = datos["labels"]
    print(f"[datos] train={len(datos['train'])} test={len(datos['test'])} clases={len(labels)}", flush=True)

    model_dir = preparar_laya_base(args.base)

    tmp = tempfile.mkdtemp()
    data = recortar(datos["train_path"], args.filas, tmp) if args.filas else datos["train_path"]

    config = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        text_column=TEXT_COL,
        label_column=LABEL_COL,
        eval_data=datos["test_path"],
    )

    print("[laya] entrenando ...", flush=True)
    resumen = finetune(data, model_dir, args.salida, config=config)
    print("[laya] resumen:", json.dumps(resumen, default=str, ensure_ascii=False)[:1500], flush=True)
    print(f"[laya] checkpoint guardado en {args.salida}", flush=True)

    print("[laya] prediciendo test (200 filas no vistas en entrenamiento) ...", flush=True)
    textos_test = [r[TEXT_COL] for r in datos["test"]]
    y_test = [r[LABEL_COL].strip() for r in datos["test"]]
    preds = predecir_laya(args.salida, textos_test, labels)
    evaluar_modelo("laya_ft", preds, y_test, labels, args.resultados)
    print("\n[laya] OK: entrenó, guardó, recargó y evaluó sobre test.", flush=True)


if __name__ == "__main__":
    main()
