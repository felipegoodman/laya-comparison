import argparse
import csv
import os
import sqlite3
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
for path in (_ROOT, _DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from categorias import CATEGORIES  # noqa: E402
from clasificadores import MODELO_DEFAULT, REGISTRO, parse_modelos  # noqa: E402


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

DB_PATH = Path(os.environ.get("CLF_DB_PATH") or (_ROOT / "clf_emails.sqlite3"))
DEFAULT_LIMIT = 400
OUTPUT_CSV = _DIR / "classified_emails.csv"

# Columnas por modelo. Con un solo modelo van sin prefijo; con varios, prefijo "<nombre>_".
COLUMNAS = [
    "categoria", "categoria_modelo", "probabilidad",
    "margen", "destination", "segundos", "requiere_revision",
]


def leer_correos(limit: int = DEFAULT_LIMIT):
    """Primeros N registros de clf_emails (por id) con cuerpo_texto no vacío."""
    if not DB_PATH.is_file():
        raise SystemExit(f"No existe la base de datos: {DB_PATH} (ajusta CLF_DB_PATH en .env)")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        rows = con.execute(
            """
            SELECT id, remitente, asunto, cuerpo_texto
            FROM clf_emails
            WHERE cuerpo_texto IS NOT NULL AND TRIM(cuerpo_texto) <> ''
            ORDER BY id
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        con.close()
    return [
        {
            "id": row_id,
            "from": (remitente or "").strip(),
            "subject": (asunto or "").strip(),
            "body": cuerpo.strip(),
        }
        for row_id, remitente, asunto, cuerpo in rows
    ]


def classify_emails(correos, clasificadores):
    """Clasifica cada correo con cada modelo ya cargado y escribe el CSV."""
    multi = len(clasificadores) > 1
    prefijos = [f"{c.nombre}_" if multi else "" for c in clasificadores]

    rows = []
    for email in correos:
        row = {"id": email["id"], "from": email["from"], "subject": email["subject"]}
        for clf, pre in zip(clasificadores, prefijos):
            p = clf.clasificar(email["subject"], email["body"], email["from"])
            row[pre + "categoria"] = p.categoria
            row[pre + "categoria_modelo"] = p.modelo
            row[pre + "probabilidad"] = p.probabilidad
            row[pre + "margen"] = p.margen
            row[pre + "destination"] = CATEGORIES.destinations.get(p.categoria, "")
            row[pre + "segundos"] = p.segundos
            row[pre + "requiere_revision"] = p.categoria == CATEGORIES.manual
        rows.append(row)

    fieldnames = ["id", "from", "subject"] + [
        pre + col for pre in prefijos for col in COLUMNAS
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def classification_pipeline(lang="es", limit=DEFAULT_LIMIT, modelos=(MODELO_DEFAULT,)):
    # Cargar modelos antes de leer la base: si falta algo (servicio Kev, Laya), falla rápido.
    clasificadores = [REGISTRO[m](CATEGORIES, lang=lang) for m in modelos]
    for clf in clasificadores:
        clf.cargar()

    correos = leer_correos(limit)
    if not correos:
        raise SystemExit("No hay correos con cuerpo_texto en clf_emails")
    print(f"Correos a clasificar: {len(correos)}")

    classify_emails(correos, clasificadores)
    return correos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasifica correos de clf_emails (SQLite).")
    parser.add_argument("--lang", default="es", help="idioma para Laya")
    parser.add_argument("--n", type=int, default=DEFAULT_LIMIT, help="primeros N correos (por id)")
    parser.add_argument(
        "--modelos",
        default=None,
        help="números de modelo separados por coma. 1=laya, 2=kev. Default: 1",
    )
    args = parser.parse_args()

    if args.n < 1:
        raise SystemExit("--n debe ser mayor que 0")
    if args.modelos is None:
        print("No indicaste --modelos: se usa Laya (1) por defecto.")
        modelos = [MODELO_DEFAULT]
    else:
        try:
            modelos = parse_modelos(args.modelos)
        except ValueError as e:
            raise SystemExit(str(e))
    print("Modelos: " + ", ".join(REGISTRO[m].nombre for m in modelos))

    try:
        classification_pipeline(lang=args.lang, limit=args.n, modelos=modelos)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Pipeline completed successfully -> {OUTPUT_CSV}")
