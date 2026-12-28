"""Modelos zero-shot (NLI) para clasificar correos.

Cada categoría de categories.json entra como etiqueta candidata con su descripción
(el mismo criterio que usan Laya y GLiNER). El modelo NLI puntúa cada etiqueta dentro de
la plantilla de hipótesis y el softmax sobre esas puntuaciones da las probabilidades.

Siempre corren en CPU (device=-1): el torch instalado es solo CPU.

Modelos (Hugging Face):
    3  Recognai/bert-base-spanish-wwm-cased-xnli      (MIT, BETO, 110M)
    4  Recognai/zeroshot_selectra_small               (Apache 2.0, 22M)
    5  Recognai/zeroshot_selectra_medium              (Apache 2.0, 41M)
    6  joeddav/xlm-roberta-large-xnli                 (MIT, XLM-R large, multilingüe)
    7  MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (MIT, multilingüe)
    8  Horizon-Labs/multilingual-zeroshot-small       (Apache 2.0, ModernBERT, multilingüe)
"""

from .base import Clasificador

# Plantilla de hipótesis para todos los modelos zero-shot.
HYPOTHESIS_TEMPLATE = "El contenido de este correo corresponde a {}."


class ZeroShotClasificador(Clasificador):
    modelo_hf = None  # id del repositorio en Hugging Face; lo fijan las subclases
    hypothesis_template = HYPOTHESIS_TEMPLATE

    def cargar(self):
        # Import tardío: solo se necesita transformers si se usa un modelo zero-shot.
        from transformers import pipeline

        self._etiquetas = {}
        for cid, descripcion in self.cats.descriptions.items():
            etiqueta = descripcion.rstrip(".")
            if etiqueta in self._etiquetas:
                raise SystemExit(f"Descripción repetida en categories.json: {cid}")
            self._etiquetas[etiqueta] = cid

        self._clf = pipeline(
            "zero-shot-classification",
            model=self.modelo_hf,
            device=-1,  # CPU
        )

    def predecir(self, subject, body, sender):
        texto = f"From: {sender}\nSubject: {subject}\n\n{body}"
        res = self._clf(
            texto,
            candidate_labels=list(self._etiquetas),
            hypothesis_template=self.hypothesis_template,
            multi_label=False,
        )
        probs = {self._etiquetas[lbl]: float(sc) for lbl, sc in zip(res["labels"], res["scores"])}
        modelo = max(probs, key=probs.get)
        return modelo, probs


class BertXnliClasificador(ZeroShotClasificador):
    nombre = "bert_xnli"
    modelo_hf = "Recognai/bert-base-spanish-wwm-cased-xnli"


class SelectraSmallClasificador(ZeroShotClasificador):
    nombre = "selectra_small"
    modelo_hf = "Recognai/zeroshot_selectra_small"


class SelectraMediumClasificador(ZeroShotClasificador):
    nombre = "selectra_medium"
    modelo_hf = "Recognai/zeroshot_selectra_medium"


class XlmrXnliClasificador(ZeroShotClasificador):
    nombre = "xlmr_xnli"
    modelo_hf = "joeddav/xlm-roberta-large-xnli"


class MdebertaXnliClasificador(ZeroShotClasificador):
    nombre = "mdeberta_xnli"
    modelo_hf = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


class HorizonSmallClasificador(ZeroShotClasificador):
    nombre = "horizon_small"
    modelo_hf = "Horizon-Labs/multilingual-zeroshot-small"
