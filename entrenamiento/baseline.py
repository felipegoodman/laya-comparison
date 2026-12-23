"""Línea base sobre el test de consultas-unlu. Correr ANTES de entrenar.

Modelos:
  mayoria    clase más frecuente de train (piso mínimo)
  tfidf_lr   TF-IDF + regresión logística entrenada con train
  laya_base  checkpoint de Laya sin entrenar (solo con --laya; mejor en GPU)

Salida en --resultados (por defecto resultados/):
  baseline_metricas.json   métricas por modelo
  baseline_preds.json      predicciones sobre test.csv, en el mismo orden (lo usa la comparación)

Uso en Kaggle:
    !python baseline.py --laya
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datos_unlu import LABEL_COL, TEXT_COL, cargar  # noqa: E402
from metricas import calcular_metricas, guardar_json  # noqa: E402
from predictores import (  # noqa: E402
    predecir_laya,
    predecir_mayoria,
    predecir_tfidf,
    preparar_laya_base,
)


def main():
    p = argparse.ArgumentParser(description="Línea base sobre consultas-unlu")
    p.add_argument("--laya", action="store_true", help="incluir Laya base sin entrenar")
    p.add_argument("--laya-base", default="laya_base", help="carpeta donde se baja el checkpoint base")
    p.add_argument("--resultados", default="resultados")
    args = p.parse_args()

    datos = cargar()
    labels = datos["labels"]
    train_textos = [r[TEXT_COL] for r in datos["train"]]
    train_labels = [r[LABEL_COL].strip() for r in datos["train"]]
    test_textos = [r[TEXT_COL] for r in datos["test"]]
    y = [r[LABEL_COL].strip() for r in datos["test"]]
    print(f"[baseline] train={len(train_textos)} test={len(test_textos)} clases={len(labels)}", flush=True)

    preds = {}
    preds["mayoria"] = predecir_mayoria(train_labels, len(y))
    print("[baseline] mayoria lista", flush=True)
    preds["tfidf_lr"] = predecir_tfidf(train_textos, train_labels, test_textos)
    print("[baseline] tfidf_lr lista", flush=True)
    if args.laya:
        model_dir = preparar_laya_base(args.laya_base)
        preds["laya_base"] = predecir_laya(model_dir, test_textos, labels)
        print("[baseline] laya_base lista", flush=True)

    resultados = Path(args.resultados)
    met = {}
    print("", flush=True)
    for nombre, pr in preds.items():
        met[nombre] = calcular_metricas(y, pr, labels)
        print(
            f"{nombre:<10} accuracy={met[nombre]['accuracy']:.4f} "
            f"macro_f1={met[nombre]['macro_f1']:.4f}",
            flush=True,
        )
    guardar_json(resultados / "baseline_metricas.json", met)
    guardar_json(resultados / "baseline_preds.json", preds)
    print(f"\n[baseline] guardado en {resultados}/ (baseline_metricas.json, baseline_preds.json)", flush=True)


if __name__ == "__main__":
    main()
