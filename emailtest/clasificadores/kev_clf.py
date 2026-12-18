"""Modelo 2: Kev (jaredpalmer/kev-0.8b) servido por `python -m kev.serve`.

El servicio expone POST /v1/systemone. Se usa solo la pregunta `choice`
con las categorías de categories.json; las probabilidades ya vienen por nombre.

Variables en .env:
    KEV_URL=http://127.0.0.1:8009     (puerto donde corre kev.serve)
    KEV_MODEL=kev-latest              (opcional)
"""

import json
import os
import urllib.error
import urllib.request

from .base import Clasificador

INSTRUCCION = (
    "Según el asunto y el cuerpo del correo, a qué categoría pertenece. "
    "Elige una sola categoría de la lista. "
    "Si el mensaje es ambiguo o no encaja claramente en ninguna, "
    "elige la categoría de revisión humana."
)


class KevClasificador(Clasificador):
    nombre = "kev"

    def cargar(self):
        self._url = os.environ.get("KEV_URL", "http://127.0.0.1:8009").rstrip("/")
        self._model = os.environ.get("KEV_MODEL", "kev-latest")
        try:
            with urllib.request.urlopen(self._url + "/v1/models", timeout=10) as r:
                r.read()
        except Exception as exc:
            raise SystemExit(
                f"No responde Kev en {self._url} ({exc}). "
                "Levanta el servicio con: python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009"
            )

    def predecir(self, subject, body, sender):
        state = f"From: {sender}\nSubject: {subject}\n\n{body}"
        payload = {
            "state": state,
            "model": self._model,
            "questions": {
                "categoria": {
                    "type": "choice",
                    "instructions": INSTRUCCION,
                    "criteria": self.cats.descriptions,
                },
            },
        }
        req = urllib.request.Request(
            self._url + "/v1/systemone",
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            detalle = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Kev respondió {exc.code}: {detalle}")

        ans = resp["answers"]["categoria"]
        modelo = str(ans["choice"])
        probs = {k: float(v) for k, v in ans["probabilities"].items()}
        return modelo, probs
