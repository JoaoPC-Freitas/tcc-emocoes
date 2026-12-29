# app/predict_transformer.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Emoções Ekman 6+1 usadas na aplicação
EMOTIONS: List[str] = [
    "alegria",
    "tristeza",
    "raiva",
    "medo",
    "nojo",
    "surpresa",
    "desprezo",
]

# Agrupamento por valência (positivo x negativo)
POSITIVE = {"alegria", "surpresa"}
NEGATIVE = {"tristeza", "raiva", "medo", "nojo", "desprezo"}

# Caminho padrão do modelo transformer (pasta que você treinou)
MODEL_DIR = Path(os.getenv("TRANSFORMER_MODEL_DIR", "models/ekman_transformer")).resolve()


def apply_valence_gate(label: str, probs: Dict[str, float]) -> str:
    """
    Ajusta o rótulo quando a valência geral do texto é negativa.

    Ideia:
      - Se o modelo escolheu uma emoção POSITIVA (alegria/surpresa),
        mas a soma das probabilidades NEGATIVAS for bem maior,
        trocamos o rótulo para a melhor emoção NEGATIVA.

      - Ex.: texto carregado de tristeza/medo, mas com um pouco de alegria.
             Se NEGATIVE >> POSITIVE, forçamos tristeza/medo/raiva etc.
    """
    if label not in POSITIVE:
        return label

    pos_score = sum(probs.get(e, 0.0) for e in POSITIVE)
    neg_score = sum(probs.get(e, 0.0) for e in NEGATIVE)

    # margem: só corrige se o "lado negativo" estiver bem mais forte
    if (neg_score - pos_score) > 0.15:
        # escolhe entre as emoções negativas qual tem maior probabilidade
        best_neg = max(NEGATIVE, key=lambda e: probs.get(e, 0.0))
        return best_neg

    return label


class TransformerPredictor:
    """
    Wrapper para o modelo transformer Ekman 6+1.

    Usa tokenizer + modelo salvos em models/ekman_transformer e expõe
    a mesma interface do Predictor antigo:
      - predict(text) -> (label, probs)
      - predict_batch(texts) -> [{text, label, probs}, ...]
    """

    def __init__(self, model_dir: Path | str | None = None):
        model_dir = Path(model_dir) if model_dir else MODEL_DIR

        if not model_dir.exists():
            raise RuntimeError(f"Diretório do modelo transformer não encontrado: {model_dir}")

        # carrega tokenizer e modelo
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

        labels_path = model_dir / "labels.json"
        if labels_path.exists():
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
        else:
            # fallback – deveria bater com labels.json
            labels = EMOTIONS

        self.id2label = {i: lbl for i, lbl in enumerate(labels)}

        # usa CPU (se tiver GPU no futuro, dá pra trocar aqui por "cuda")
        self.device = torch.device("cpu")
        self.model.to(self.device)

    @torch.inference_mode()
    def predict(self, text: str) -> Tuple[str, Dict[str, float]]:
        """Prediz a emoção principal e o vetor de probabilidades para um texto."""
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        logits = outputs.logits[0]
        probs_tensor = torch.softmax(logits, dim=-1).cpu()
        probs = probs_tensor.tolist()

        probs_map: Dict[str, float] = {
            self.id2label[i]: float(p) for i, p in enumerate(probs)
        }

        # rótulo bruto do modelo
        raw_label = max(probs_map.items(), key=lambda kv: kv[1])[0]
        # rótulo ajustado pelo "portão de valência"
        label = apply_valence_gate(raw_label, probs_map)

        return label, probs_map

    @torch.inference_mode()
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Prediz emoções para uma lista de textos."""
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        logits = outputs.logits
        probs_all = torch.softmax(logits, dim=-1).cpu().tolist()

        out: List[Dict] = []
        for text, probs in zip(texts, probs_all):
            probs_map: Dict[str, float] = {
                self.id2label[i]: float(p) for i, p in enumerate(probs)
            }
            raw_label = max(probs_map.items(), key=lambda kv: kv[1])[0]
            label = apply_valence_gate(raw_label, probs_map)
            out.append({"text": text, "label": label, "probs": probs_map})

        return out
