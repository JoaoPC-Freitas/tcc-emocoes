
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight
import joblib

EKMAN_LABELS = ["alegria", "tristeza", "raiva", "medo", "nojo", "surpresa", "desprezo"]


# -------------------- IO --------------------
def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    return df

def read_text_label_csv(path: Path) -> pd.DataFrame:
    df = _normalize_cols(pd.read_csv(path))
    if "text" not in df.columns or "label" not in df.columns:
        raise KeyError(f"CSV {path} precisa conter colunas 'text' e 'label'. Tem: {df.columns.tolist()}")
    df = df.dropna(subset=["text", "label"])
    df = df[df["label"].isin(EKMAN_LABELS)]
    return df[["text", "label"]]

def load_data(data_path: str | Path) -> tuple[list[str], list[str]]:
    p = Path(data_path)
    if p.is_dir():
        frames = []
        for f in p.glob("*.csv"):
            try:
                frames.append(read_text_label_csv(f))
            except Exception:
                pass
        if not frames:
            raise RuntimeError(f"Nenhum CSV válido encontrado em {p}")
        df = pd.concat(frames, ignore_index=True)
    else:
        df = read_text_label_csv(p)
    return df["text"].tolist(), df["label"].tolist()


# -------------------- Vetorização --------------------
def build_vectorizer():
    v_word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2),
        min_df=2, max_df=0.9, sublinear_tf=True,
        strip_accents="unicode"
    )
    v_char = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5),
        min_df=2, sublinear_tf=True
    )
    return FeatureUnion([("w", v_word), ("c", v_char)])


# -------------------- Treino + thresholds --------------------
def train_and_calibrate(Xtr, ytr, Xval, yval):
    # pesos balanceados pelas frequências observadas
    uniq = np.unique(ytr)
    weights = compute_class_weight(class_weight="balanced", classes=uniq, y=np.array(ytr))
    weight_map = {lbl: float(w) for lbl, w in zip(uniq, weights)}

    # opcional: deixar "desprezo" mais conservador (menos peso)
    if "desprezo" in weight_map:
        weight_map["desprezo"] *= 0.7

    base = LinearSVC(C=1.0, class_weight=weight_map)
    clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    clf.fit(Xtr, ytr)

    # Probabilidades no conjunto de validação
    proba_val = clf.predict_proba(Xval)        # shape (n_amostras, n_classes)
    classes = list(clf.classes_)               # ordem real usada pelo modelo

    # alvos de precisão por classe (mais rígido p/ "desprezo")
    target_precision = {
        "alegria": 0.85,
        "tristeza": 0.72,
        "raiva": 0.75,
        "medo": 0.75,
        "nojo": 0.80,
        "surpresa": 0.70,
        "desprezo": 0.90
    }

    thresholds: dict[str, float] = {}
    for j, lbl in enumerate(classes):
        y_true = (np.array(yval) == lbl).astype(int)
        y_score = proba_val[:, j]
        prec, rec, thr = precision_recall_curve(y_true, y_score)

        # escolhe o MENOR threshold que atinge a precisão alvo; senão, p95
        thr_sel = None
        for p, t in zip(prec, np.append(thr, 1.0)):
            if p >= target_precision.get(lbl, 0.7):
                thr_sel = float(t)
                break
        if thr_sel is None:
            thr_sel = float(np.quantile(y_score, 0.95))
        thresholds[lbl] = round(thr_sel, 4)

    return clf, classes, thresholds


# -------------------- Main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training/data_balanced.csv",
                    help="CSV (ou pasta) com colunas text,label já mapeadas p/ EKMAN 6+1")
    ap.add_argument("--outdir", default="models/ekman_baseline",
                    help="pasta de saída dos artefatos")
    args = ap.parse_args()

    texts, labels = load_data(args.data)

    # split: treino/validação/teste
    X_tr_all, X_te, y_tr_all, y_te = train_test_split(
        texts, labels, test_size=0.20, random_state=42, stratify=labels
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_all, y_tr_all, test_size=0.20, random_state=42, stratify=y_tr_all
    )

    vect = build_vectorizer()
    X_tr_vec  = vect.fit_transform(X_tr)
    X_val_vec = vect.transform(X_val)
    X_te_vec  = vect.transform(X_te)

    clf, classes, thresholds = train_and_calibrate(X_tr_vec, y_tr, X_val_vec, y_val)

    # avaliação rápida
    y_pred = clf.predict(X_te_vec)
    print(classification_report(y_te, y_pred, digits=3))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    joblib.dump(vect, outdir / "vectorizer_tfidf.joblib")
    joblib.dump(clf,  outdir / "model.joblib")

    (outdir / "labels.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (outdir / "thresholds.json").write_text(
        json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (outdir / "version.txt").write_text(
        "baseline-tfidf-linearsvc-calibrated\n", encoding="utf-8"
    )

    # snapshot de versões (opcional)
    try:
        import sklearn, numpy, scipy, sys
        env = {"python": sys.version, "sklearn": sklearn.__version__,
               "numpy": numpy.__version__, "scipy": scipy.__version__}
        (outdir / "env_versions.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    except Exception:
        pass


if __name__ == "__main__":
    main()
