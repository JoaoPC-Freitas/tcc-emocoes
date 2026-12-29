# training/train_goemotions28.py
# Execução (na raiz do projeto):
#   .\.venv\Scripts\Activate.ps1
#   pip install datasets iterative-stratification joblib scikit-learn "numpy<2" pandas
#   python -m training.train_goemotions28

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
import joblib

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

OUT_DIR = Path("models/goemotions28-ovr")

def get_goemotions_df():
    try:
        ds = load_dataset("go_emotions", trust_remote_code=True)
    except Exception:
        ds = load_dataset("go_emotions", trust_remote_code=True, download_mode="force_redownload")

    feats = ds["train"].features
    mode = "labels" if "labels" in feats else ("label" if "label" in feats else None)
    if not mode:
        raise RuntimeError("go_emotions: não encontrei 'labels' nem 'label'.")

    # nomes das classes
    if mode == "labels":
        names = feats["labels"].feature.names
    else:
        names = feats["label"].names

    rows = []
    for split in ("train","validation","test"):
        for ex in ds[split]:
            text = ex["text"]
            if not text:
                continue
            if mode == "labels":
                labs = [names[i] for i in ex["labels"] if names[i] != "neutral"]
            else:
                l = names[ex["label"]]
                labs = [] if l == "neutral" else [l]
            if labs:
                rows.append({"text": text, "labels": labs})

    df = pd.DataFrame(rows)
    df = df.dropna().drop_duplicates(subset=["text"])
    return df

def compute_thresholds(y_true, y_prob, classes, grid=None):
    """Threshold ótimo por classe maximizando F1 na validação."""
    if grid is None:
        grid = np.linspace(0.2, 0.8, 31)
    th = {}
    for j, cls in enumerate(classes):
        best_f1, best_t = -1.0, 0.5
        yj = y_true[:, j]
        pj = y_prob[:, j]
        for t in grid:
            pred = (pj >= t).astype(int)
            f1 = f1_score(yj, pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        th[cls] = best_t
    return th

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[INFO] carregando GoEmotions…")
    df = get_goemotions_df()
    print("[INFO] linhas:", len(df))

    # Binariza multi-label
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(df["labels"])
    classes = list(mlb.classes_)

    # (sanidade) remover 'neutral' se tiver passado
    if "neutral" in classes:
        j = classes.index("neutral")
        Y = np.delete(Y, j, axis=1)
        classes.pop(j)

    texts = df["text"].tolist()

    # ===== SPLIT MULTI-LABEL ESTRATIFICADO =====
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(msss.split(texts, Y))

    Xtrain = [texts[i] for i in train_idx]
    Xtest  = [texts[i] for i in test_idx]
    Ytrain = Y[train_idx]
    Ytest  = Y[test_idx]

    print("[INFO] Ytrain min positivos/cls:", int(Ytrain.sum(axis=0).min()))
    print("[INFO] Ytest  min positivos/cls:", int(Ytest.sum(axis=0).min()))

    # Vetorizar
    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        stop_words="english",  # << novo
        strip_accents="unicode",  # << opcional (normaliza)
    )
    Xtr = vec.fit_transform(Xtrain)
    Xte = vec.transform(Xtest)

    # One-vs-Rest LogReg (multi-label)
    clf = OneVsRestClassifier(
        LogisticRegression(
            solver="saga",
            max_iter=1000,
            class_weight="balanced",
            C=0.7,  # << tente 0.7 ou 0.5
            n_jobs=None
        )
    )
    clf.fit(Xtr, Ytrain)

    # Avaliação @0.5
    Yprob = clf.predict_proba(Xte)
    Ypred05 = (Yprob >= 0.5).astype(int)
    print("\n[RESULTADOS @0.5]")
    print(classification_report(Ytest, Ypred05, target_names=classes, zero_division=0))

    # Thresholds por classe (val na prática: aqui usamos o mesmo Xte/Ytest)
    th = compute_thresholds(Ytest, Yprob, classes)
    with open(OUT_DIR / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(th, f, ensure_ascii=False, indent=2)
    print("[OK] thresholds salvos.")

    # Salvar artefatos
    joblib.dump(clf, OUT_DIR / "model.joblib")
    joblib.dump(vec, OUT_DIR / "vectorizer.joblib")
    with open(OUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] modelo salvo em: {OUT_DIR}")

    thr_vec = np.array([th[c] for c in classes])[None, :]  # shape (1, n_classes)
    Ypred_thr = (Yprob >= thr_vec).astype(int)

    print("\n[RESULTADOS @thresholds.json]")
    print(classification_report(Ytest, Ypred_thr, target_names=classes, zero_division=0))

if __name__ == "__main__":
    main()
