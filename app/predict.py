# app/predict.py
from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Tuple
import json
import os

import joblib
import numpy as np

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

# ----------------- Caminho dos artefatos -----------------
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/ekman_baseline")).resolve()


# ----------------- Bundle de modelo -----------------
class ModelBundle:
    def __init__(self, vectorizer, model, labels: List[str], thresholds: Dict[str, float]):
        self.vectorizer = vectorizer
        self.model = model
        self.labels = labels
        self.thresholds = thresholds


def load_bundle(dirpath: Path = MODEL_DIR) -> ModelBundle:
    vec = joblib.load(dirpath / "vectorizer_tfidf.joblib")
    clf = joblib.load(dirpath / "model.joblib")

    labels_path = dirpath / "labels.json"
    if labels_path.exists():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
    else:
        labels = EMOTIONS[:]  # fallback

    thr_path = dirpath / "thresholds.json"
    if thr_path.exists():
        thresholds: Dict[str, float] = json.loads(thr_path.read_text(encoding="utf-8"))
    else:
        thresholds = {}

    return ModelBundle(vec, clf, labels, thresholds)


# Bundle padrão carregado no import (via env MODEL_DIR, se definido)
BUNDLE = load_bundle()

# Exports auxiliares (se algum código antigo usar)
DEFAULT_LABELS = BUNDLE.labels
DEFAULT_THRESHOLDS = BUNDLE.thresholds


# ----------------- Thresholds -----------------
def _apply_thresholds(probs_map: Dict[str, float], thresholds: Dict[str, float]) -> Dict[str, float]:
    if not thresholds:
        return probs_map

    # melhor classe ANTES de aplicar limiares
    best_lbl, best_p = max(probs_map.items(), key=lambda kv: kv[1])

    out: Dict[str, float] = {}
    for lbl, p in probs_map.items():
        thr = float(thresholds.get(lbl, 0.5))
        out[lbl] = 0.0 if p < thr else p

    # se tudo zerou, preserva a emoção dominante
    if all(v == 0.0 for v in out.values()):
        out[best_lbl] = best_p

    return out


# ----------------- Predição de módulo -----------------
def predict_one(text: str) -> Tuple[str, Dict[str, float]]:
    X = BUNDLE.vectorizer.transform([text])
    proba = BUNDLE.model.predict_proba(X)[0]
    order = list(BUNDLE.model.classes_)

    raw_probs = {lbl: float(p) for lbl, p in zip(order, proba)}
    thr_probs = _apply_thresholds(raw_probs, BUNDLE.thresholds)
    label = max(thr_probs.items(), key=lambda kv: kv[1])[0]
    return label, raw_probs


def predict_batch(texts: List[str]) -> List[Dict]:
    X = BUNDLE.vectorizer.transform(texts)
    proba = BUNDLE.model.predict_proba(X)
    order = list(BUNDLE.model.classes_)

    out: List[Dict] = []
    for i, txt in enumerate(texts):
        raw_probs = {lbl: float(p) for lbl, p in zip(order, proba[i])}
        thr_probs = _apply_thresholds(raw_probs, BUNDLE.thresholds)
        label = max(thr_probs.items(), key=lambda kv: kv[1])[0]
        out.append({"text": txt, "label": label, "probs": raw_probs})
    return out


# ----------------- Compat Layer -----------------
class Predictor:
    def __init__(self, model_dir: Path | str | None = None):
        if model_dir:
            self.bundle = load_bundle(Path(model_dir))
        else:
            self.bundle = BUNDLE

    @property
    def labels(self) -> List[str]:
        return list(self.bundle.labels)

    @property
    def thresholds(self) -> Dict[str, float]:
        return dict(self.bundle.thresholds)

    def predict(self, text: str) -> Tuple[str, Dict[str, float]]:
        X = self.bundle.vectorizer.transform([text])
        proba = self.bundle.model.predict_proba(X)[0]
        order = list(self.bundle.model.classes_)

        raw_probs: Dict[str, float] = {lbl: float(p) for lbl, p in zip(order, proba)}
        thr_probs = _apply_thresholds(raw_probs, self.bundle.thresholds)
        label = max(thr_probs.items(), key=lambda kv: kv[1])[0]
        return label, raw_probs

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        X = self.bundle.vectorizer.transform(texts)
        proba = self.bundle.model.predict_proba(X)
        order = list(self.bundle.model.classes_)

        out: List[Dict] = []
        for i, txt in enumerate(texts):
            raw_probs: Dict[str, float] = {lbl: float(p) for lbl, p in zip(order, proba[i])}
            thr_probs = _apply_thresholds(raw_probs, self.bundle.thresholds)
            label = max(thr_probs.items(), key=lambda kv: kv[1])[0]
            out.append({"text": txt, "label": label, "probs": raw_probs})
        return out
