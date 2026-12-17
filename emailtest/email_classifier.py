import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from imap_tools import MailBox
from bs4 import BeautifulSoup
from laya import Router

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
for path in (_ROOT, _DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from classifier import classify

CATEGORIES_JSON = _ROOT / "categories.json"
REVIEW_ID = "OTROS_para_REVISAR"  # categoría de revisión humana en categories.json


def load_categories(path: Path = CATEGORIES_JSON) -> SimpleNamespace:
    """Lee categories.json: descripciones (lo que ve Laya), destinos y umbrales."""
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


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


for _env_path in (_ROOT / ".env", _DIR / ".env"):
    _load_dotenv(_env_path)

IMAP_SERVER = os.environ.get("IMAP_HOST") or os.environ.get("IMAP_SERVER", "")
EMAIL_USER = os.environ.get("IMAP_USER", "")
EMAIL_PASSWORD = os.environ.get("IMAP_PASSWORD", "")

DEFAULT_LIMIT = 400
OUTPUT_JSON = Path(__file__).with_name("normalized_emails.json")
OUTPUT_CSV = Path(__file__).with_name("classified_emails.csv")


def ingest_emails(limit: int = DEFAULT_LIMIT):
    if not IMAP_SERVER or not EMAIL_USER or not EMAIL_PASSWORD:
        raise SystemExit(
            "Faltan credenciales IMAP. Define IMAP_HOST, IMAP_USER e IMAP_PASSWORD en .env"
        )
    raw_emails = []
    with MailBox(IMAP_SERVER).login(EMAIL_USER, EMAIL_PASSWORD, initial_folder="INBOX") as mailbox:
        # reverse=True: los N más recientes primero
        for msg in mailbox.fetch(limit=limit, reverse=True):
            raw_emails.append({
                "from": msg.from_,
                "to": list(msg.to),
                "subject": msg.subject,
                "text": msg.text,
                "html": msg.html,
            })
    return raw_emails


def normalize_emails(raw_emails):
    normalized = []
    for email in raw_emails:
        if email["text"]:
            body = email["text"].strip()
        else:
            body = BeautifulSoup(email["html"] or "", "html.parser").get_text(separator="\n", strip=True)

        normalized.append({
            "from": (email["from"] or "").strip(),
            "to": email["to"],
            "subject": (email["subject"] or "").strip(),
            "body": body,
        })

    OUTPUT_JSON.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return normalized


def classify_emails(normalized_emails, lang: str = "es"):
    cats = CATEGORIES
    router = Router()
    rows = []
    for email in normalized_emails:
        case = SimpleNamespace(
            subject=email["subject"],
            body=email["body"],
            sender=email["from"],
        )
        started = time.perf_counter()
        data, _routing = classify(
            router, case, lang, criteria=cats.descriptions, review_category=cats.manual,
        )
        segundos = round(time.perf_counter() - started, 3)
        modelo = data["categoria"]
        categoria, margen = apply_thresholds(modelo, data.get("probabilidades") or {}, cats)
        if categoria not in cats.descriptions:
            categoria = cats.manual
        rows.append({
            "from": email["from"],
            "subject": email["subject"],
            "categoria": categoria,
            "categoria_modelo": modelo,
            "probabilidad": data.get("probabilidad"),
            "margen": margen,
            "destination": cats.destinations.get(categoria, ""),
            "segundos": segundos,
            "requiere_revision": categoria == cats.manual,
        })

    fieldnames = [
        "from", "subject", "categoria", "categoria_modelo", "probabilidad",
        "margen", "destination", "segundos", "requiere_revision",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def classification_pipeline(
    skip_ingest=False,
    skip_normalize=False,
    skip_classify=False,
    lang="es",
    limit=DEFAULT_LIMIT,
):
    if skip_ingest:
        raw_emails = None
    else:
        raw_emails = ingest_emails(limit)
    if skip_normalize:
        normalized_emails = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))[:limit]
    else:
        if raw_emails is None:
            raise SystemExit("Sin ingest: pasa --skip-ingest junto con --skip-normalize")
        normalized_emails = normalize_emails(raw_emails)

    if not skip_classify:
        classify_emails(normalized_emails, lang=lang)

    return normalized_emails


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingesta, normaliza y clasifica correos con Laya.")
    parser.add_argument("--skip-ingest", action="store_true", help="no leer IMAP")
    parser.add_argument("--skip-normalize", action="store_true", help="usar normalized_emails.json")
    parser.add_argument("--skip-classify", action="store_true", help="no clasificar ni escribir CSV")
    parser.add_argument("--lang", default="es", help="idioma para Laya")
    parser.add_argument("--n", type=int, default=DEFAULT_LIMIT, help="primeros N correos (los más recientes)")
    args = parser.parse_args()
    if args.n < 1:
        raise SystemExit("--n debe ser mayor que 0")
    
    try:
        classification_pipeline(
        skip_ingest=args.skip_ingest,
        skip_normalize=args.skip_normalize,
        skip_classify=args.skip_classify,
        lang=args.lang,
        limit=args.n,
    )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
