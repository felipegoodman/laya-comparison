"""Modelo 1: Laya (checkpoint multilingüe, idioma es)."""

from types import SimpleNamespace

from .base import Clasificador


class LayaClasificador(Clasificador):
    nombre = "laya"

    def cargar(self):
        # Import tardío: si solo usas otro modelo, no hace falta laya instalado.
        from laya import Router
        from classifier import classify  # classifier.py de la raíz

        self._router = Router()
        self._classify = classify

    def predecir(self, subject, body, sender):
        case = SimpleNamespace(subject=subject, body=body, sender=sender)
        data, _routing = self._classify(
            self._router,
            case,
            self.lang,
            criteria=self.cats.descriptions,
            review_category=self.cats.manual,
        )
        return data["categoria"], dict(data.get("probabilidades") or {})
