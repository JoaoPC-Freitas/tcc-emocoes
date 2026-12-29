# app/predict_nuance.py
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np

class NuancePredictor:
    """
    Multi-label (28) GoEmotions com TF-IDF + OneVsRest(LogisticRegression).
    Espera: model.joblib, vectorizer.joblib, labels.json, thresholds.json (opcional)
    """
    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        self.model = joblib.load(self.model_dir / "model.joblib")
        self.vectorizer = joblib.load(self.model_dir / "vectorizer.joblib")
        with open(self.model_dir / "labels.json", "r", encoding="utf-8") as f:
            self.labels = json.load(f)
        self.thresholds = None
        th = self.model_dir / "thresholds.json"
        if th.exists():
            with open(th, "r", encoding="utf-8") as f:
                self.thresholds = json.load(f)

    @property
    def model_version(self) -> str:
        return "goemotions28-ovr"

    def predict_proba(self, text: str) -> dict[str, float]:
        X = self.vectorizer.transform([text])
        # OneVsRest + LogisticRegression possui .predict_proba
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]
        else:
            scores = self.model.decision_function(X)[0]
            e = np.exp(scores - np.max(scores))
            proba = e / e.sum()
        return {lbl: float(p) for lbl, p in zip(self.labels, proba)}

    def predict_active(self, text: str) -> list[str]:
        """Retorna labels ativas com thresholds por classe (se existirem) ou 0.5."""
        probs = self.predict_proba(text)
        out = []
        for i, lbl in enumerate(self.labels):
            thr = 0.5
            if self.thresholds and lbl in self.thresholds:
                thr = float(self.thresholds[lbl])
            if probs[lbl] >= thr:
                out.append(lbl)
        return out
