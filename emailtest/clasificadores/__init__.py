"""Registro de modelos. Cada número del flag --modelos apunta a una clase.

Para agregar un modelo: crea su archivo aquí, y agrégalo a REGISTRO.
"""

from .kev_clf import KevClasificador
from .laya_clf import LayaClasificador

REGISTRO = {
    "1": LayaClasificador,
    "2": KevClasificador,
}
MODELO_DEFAULT = "1"


def parse_modelos(texto: str) -> list[str]:
    """'1,2' -> ['1', '2']. Lanza ValueError si un número no existe."""
    ids: list[str] = []
    for parte in texto.split(","):
        num = parte.strip()
        if not num:
            continue
        if num not in REGISTRO:
            opciones = ", ".join(f"{k}={v.nombre}" for k, v in REGISTRO.items())
            raise ValueError(f"Modelo desconocido {num!r}. Opciones: {opciones}")
        if num not in ids:
            ids.append(num)
    if not ids:
        raise ValueError("--modelos está vacío")
    return ids
