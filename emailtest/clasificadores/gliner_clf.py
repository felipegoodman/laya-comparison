"""Modelo 2: GLiNER2.5-multi-Decide (fastino/GLiNER2.5-multi-Decide).

Clasificador dinámico: en cada llamada recibe el texto y las categorías de
categories.json (id + descripción). Corre en CPU, igual que los zero-shot.
"""

from .base import Clasificador

REPO = "fastino/GLiNER2.5-multi-Decide"
TASK = "categoria"


class GlinerClasificador(Clasificador):
    nombre = "gliner"

    def cargar(self):
        # Import tardío: solo se necesita gliner2 si se usa este modelo.
        from gliner2 import AutoExtractor

        self._model = AutoExtractor.from_pretrained(REPO, map_location="cpu")
        self._labels = dict(self.cats.descriptions)

    def predecir(self, subject, body, sender):
        texto = f"From: {sender}\nSubject: {subject}\n\n{body}"
        out = self._model.classify_text(
            texto,
            {TASK: {"labels": self._labels}},
            include_confidence=True,
        )
        valor = out.get(TASK)
        if isinstance(valor, dict):
            modelo = str(valor.get("label") or "")
            conf = valor.get("confidence")
        elif isinstance(valor, list):
            primero = valor[0] if valor else ""
            if isinstance(primero, dict):
                modelo = str(primero.get("label") or "")
                conf = primero.get("confidence")
            else:
                modelo = str(primero)
                conf = None
        else:
            modelo = str(valor) if valor is not None else ""
            conf = None
        probs = {modelo: float(conf)} if modelo and conf is not None else {}
        return modelo, probs
