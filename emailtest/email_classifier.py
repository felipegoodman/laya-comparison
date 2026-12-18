import argparse
import csv
import os
import socket
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

# En algunas redes Python intenta IPv6 primero para huggingface.co y se queda colgado
# (curl no, porque cae a IPv4). Si no se pide familia explícita, resolver solo IPv4.
_getaddrinfo = socket.getaddrinfo


def _solo_ipv4(host, port, family=0, type=0, proto=0, flags=0):
    if family == 0:
        family = socket.AF_INET
    return _getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = _solo_ipv4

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
PROGRESO_CADA = 10  # imprime avance cada N correos


def ruta_salida() -> Path:
    """classified_emails_<fecha y hora de fin>.csv, con la hora en que se escribe el resultado."""
    return _DIR / f"classified_emails_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"

# Columnas por modelo. Con un solo modelo van sin prefijo; con varios, prefijo "<nombre>_".
COLUMNAS = ["categoria", "probabilidad", "segundos"]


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
    """Clasifica los correos modelo por modelo, imprime el avance y escribe el CSV."""
    multi = len(clasificadores) > 1
    prefijos = [f"{c.nombre}_" if multi else "" for c in clasificadores]
    total = len(correos)

    rows = [{"id": e["id"], "from": e["from"], "subject": e["subject"]} for e in correos]
    for clf, pre in zip(clasificadores, prefijos):
        print(f"[{clf.nombre}] clasificando {total} correos...", flush=True)
        inicio = time.perf_counter()
        for i, (email, row) in enumerate(zip(correos, rows), start=1):
            p = clf.clasificar(email["subject"], email["body"], email["from"])
            row[pre + "categoria"] = p.modelo  # lo que eligió el modelo, sin umbrales
            row[pre + "probabilidad"] = p.probabilidad
            row[pre + "segundos"] = p.segundos
            if i % PROGRESO_CADA == 0 or i == total:
                print(f"[{clf.nombre}] {i}/{total} correos ({time.perf_counter() - inicio:.1f}s)", flush=True)
        print(f"[{clf.nombre}] terminado: {total} correos en {time.perf_counter() - inicio:.1f}s", flush=True)

    fieldnames = ["id", "from", "subject"] + [
        pre + col for pre in prefijos for col in COLUMNAS
    ]
    salida = ruta_salida()
    with salida.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return salida


def classification_pipeline(lang="es", limit=DEFAULT_LIMIT, modelos=(MODELO_DEFAULT,)):
    # Cargar modelos antes de leer la base: si falta algo (servicio Kev, Laya), falla rápido.
    clasificadores = [REGISTRO[m](CATEGORIES, lang=lang) for m in modelos]
    for clf in clasificadores:
        print(f"Cargando {clf.nombre} (si el modelo no está en caché, se descarga de Hugging Face)...", flush=True)
        inicio = time.perf_counter()
        clf.cargar()
        print(f"{clf.nombre} cargado en {time.perf_counter() - inicio:.1f}s", flush=True)

    correos = leer_correos(limit)
    if not correos:
        raise SystemExit("No hay correos con cuerpo_texto en clf_emails")
    print(f"Correos a clasificar: {len(correos)}", flush=True)

    return classify_emails(correos, clasificadores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasifica correos de clf_emails (SQLite).")
    parser.add_argument("--lang", default="es", help="idioma para Laya")
    parser.add_argument("--n", type=int, default=DEFAULT_LIMIT, help="primeros N correos (por id)")
    parser.add_argument(
        "--modelos",
        default=None,
        help="números de modelo separados por coma. "
        + ", ".join(f"{k}={v.nombre}" for k, v in REGISTRO.items())
        + ". Default: 1",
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
        salida = classification_pipeline(lang=args.lang, limit=args.n, modelos=modelos)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Pipeline completed successfully -> {salida}")
