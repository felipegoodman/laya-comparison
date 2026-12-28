"""Registro de modelos. Cada número del flag --modelos apunta a una clase.

Para agregar un modelo: crea su archivo aquí, y agrégalo a REGISTRO.
"""

from .gliner_clf import GlinerClasificador
from .laya_clf import LayaClasificador
from .zeroshot_clf import (
    BertXnliClasificador,
    HorizonSmallClasificador,
    MdebertaXnliClasificador,
    SelectraMediumClasificador,
    SelectraSmallClasificador,
    XlmrXnliClasificador,
)

REGISTRO = {
    "1": LayaClasificador,
    "2": GlinerClasificador,
    "3": BertXnliClasificador,
    "4": SelectraSmallClasificador,
    "5": SelectraMediumClasificador,
    "6": XlmrXnliClasificador,     # SLOW
    "7": MdebertaXnliClasificador, # SLOW
    "8": HorizonSmallClasificador, # SLOW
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
