"""Métricas, comparación contra la línea base y guardado de resultados.

Cómo se decide si un modelo mejoró:
  - Se calculan accuracy y macro-F1 sobre el MISMO test (200 filas) para la línea base y para el modelo.
  - La diferencia (modelo - base) se remuestrea con bootstrap sobre las filas de test.
  - Si el IC95 de la diferencia queda por encima de 0, mejora consistente.
    Si queda por debajo de 0, empeora. Si incluye 0, no concluyente.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def calcular_metricas(y_true, y_pred, labels):
    por_clase = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_por_clase": {l: float(v) for l, v in zip(labels, por_clase)},
    }


def _veredicto(lo, hi):
    if lo > 0:
        return "mejora consistente"
    if hi < 0:
        return "empeora consistente"
    return "no concluyente (IC95 incluye 0)"


def comparar(y_true, pred_base, pred_ft, labels, n=2000, seed=0):
    """Diferencia (fine-tuned - base) con IC95 por bootstrap sobre las mismas filas de test."""
    y = np.asarray(y_true, dtype=object)
    a = np.asarray(pred_base, dtype=object)
    b = np.asarray(pred_ft, dtype=object)

    def f1(yy, pp):
        return f1_score(yy, pp, labels=labels, average="macro", zero_division=0)

    rng = np.random.default_rng(seed)
    d_acc, d_f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), size=len(y))
        d_acc.append(accuracy_score(y[i], b[i]) - accuracy_score(y[i], a[i]))
        d_f1.append(f1(y[i], b[i]) - f1(y[i], a[i]))

    obs_acc = accuracy_score(y, b) - accuracy_score(y, a)
    obs_f1 = f1(y, b) - f1(y, a)
    lo_a, hi_a = np.percentile(d_acc, [2.5, 97.5])
    lo_f, hi_f = np.percentile(d_f1, [2.5, 97.5])
    return {
        "diff_accuracy": float(obs_acc),
        "ic95_accuracy": [float(lo_a), float(hi_a)],
        "veredicto_accuracy": _veredicto(lo_a, hi_a),
        "diff_macro_f1": float(obs_f1),
        "ic95_macro_f1": [float(lo_f), float(hi_f)],
        "veredicto_macro_f1": _veredicto(lo_f, hi_f),
    }


def guardar_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluar_modelo(nombre, preds, y_true, labels, resultados):
    """Calcula métricas del modelo, las compara con baseline_preds.json y guarda todo en `resultados`."""
    resultados = Path(resultados)
    resultados.mkdir(parents=True, exist_ok=True)

    etiquetas = set(labels)
    invalidas = sum(1 for p in preds if p not in etiquetas)
    met = calcular_metricas(y_true, preds, labels)
    met["predicciones_invalidas"] = invalidas
    guardar_json(resultados / f"{nombre}_metricas.json", met)
    guardar_json(resultados / f"{nombre}_preds.json", preds)
    print(
        f"\n[{nombre}] n={met['n']} accuracy={met['accuracy']:.4f} "
        f"macro_f1={met['macro_f1']:.4f} predicciones_invalidas={invalidas}",
        flush=True,
    )

    base_path = resultados / "baseline_preds.json"
    if not base_path.exists():
        print(
            "[comparar] No existe baseline_preds.json. Corre baseline.py ANTES de entrenar "
            "para poder medir la mejora.",
            flush=True,
        )
        return met

    base = json.loads(base_path.read_text(encoding="utf-8"))
    comparaciones = {}
    print(f"[comparar] {nombre} vs línea base (diferencia = modelo - base, IC95 bootstrap):", flush=True)
    for base_nombre, base_preds in base.items():
        c = comparar(y_true, base_preds, preds, labels)
        comparaciones[base_nombre] = c
        print(
            f"  vs {base_nombre:<10} accuracy {c['diff_accuracy']:+.4f} "
            f"IC95 {[round(x, 4) for x in c['ic95_accuracy']]} -> {c['veredicto_accuracy']}",
            flush=True,
        )
        print(
            f"  {'':<13} macro_f1 {c['diff_macro_f1']:+.4f} "
            f"IC95 {[round(x, 4) for x in c['ic95_macro_f1']]} -> {c['veredicto_macro_f1']}",
            flush=True,
        )
    guardar_json(resultados / f"comparacion_{nombre}.json", comparaciones)
    return met
