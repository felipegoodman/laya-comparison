"""Clase base: cada modelo solo implementa `cargar` y `predecir`.

La regla de umbrales (categorias.py) es la misma para todos los modelos,
así la comparación es justa.
"""

import time
from dataclasses import dataclass

from categorias import apply_thresholds


@dataclass
class Prediccion:
    categoria: str       # categoría final, después de umbrales
    modelo: str          # lo que eligió el modelo, sin umbrales
    probabilidad: float | None
    margen: float | None
    segundos: float


class Clasificador:
    nombre = "base"  # prefijo de columnas en el CSV cuando hay varios modelos

    def __init__(self, cats, lang: str = "es"):
        self.cats = cats
        self.lang = lang

    def cargar(self):
        """Carga el modelo. Se llama una vez antes de procesar correos."""

    def predecir(self, subject: str, body: str, sender: str) -> tuple[str, dict]:
        """Devuelve (categoria_elegida, {categoria: probabilidad})."""
        raise NotImplementedError

    def clasificar(self, subject: str, body: str, sender: str) -> Prediccion:
        started = time.perf_counter()
        modelo, probs = self.predecir(subject, body, sender)
        segundos = round(time.perf_counter() - started, 3)

        categoria, margen = apply_thresholds(modelo, probs, self.cats)
        if categoria not in self.cats.descriptions:
            categoria = self.cats.manual
        probabilidad = probs.get(modelo)
        return Prediccion(
            categoria=categoria,
            modelo=modelo,
            probabilidad=None if probabilidad is None else float(probabilidad),
            margen=margen,
            segundos=segundos,
        )
