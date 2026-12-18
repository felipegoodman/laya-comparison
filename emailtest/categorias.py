"""Carga categories.json: descripciones (lo que ve el modelo), destinos y umbrales."""

import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES_JSON = ROOT / "categories.json"
REVIEW_ID = "OTROS_para_REVISAR"  # categoría de revisión humana en categories.json


def load_categories(path: Path = CATEGORIES_JSON) -> SimpleNamespace:
    config = json.loads(path.read_text(encoding="utf-8"))
    cats = config["categories"]
    ids = [c["id"] for c in cats]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"Hay ids repetidos en {path.name}")
    if REVIEW_ID not in ids:
        raise SystemExit(f"Falta la categoría de revisión {REVIEW_ID} en {path.name}")
    default_threshold = float(config.get("defaultThreshold", 0.0))
    return SimpleNamespace(
        descriptions={c["id"]: c["description"] for c in cats},
        destinations={c["id"]: c["destination"] for c in cats},
        thresholds={c["id"]: float(c.get("threshold", default_threshold)) for c in cats},
        min_margin=float(config.get("minMargin", 0.0)),
        manual=REVIEW_ID,
    )


CATEGORIES = load_categories()


def apply_thresholds(categoria, probs, cats):
    """Si la probabilidad o el margen no llegan al umbral, el correo va a revisión manual.

    Devuelve (categoria_final, margen). El margen es p(elegida) - p(segunda).
    """
    if categoria == cats.manual or categoria not in probs:
        return categoria, None
    p = float(probs[categoria])
    otros = [float(v) for k, v in probs.items() if k != categoria]
    margen = p - max(otros) if otros else p
    if p < cats.thresholds[categoria] or margen < cats.min_margin:
        return cats.manual, round(margen, 3)
    return categoria, round(margen, 3)
