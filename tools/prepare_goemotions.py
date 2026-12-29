# tools/prepare_goemotions.py
# Baixa GoEmotions, detecta automaticamente 'labels' (multi) ou 'label' (single),
# mapeia para Ekman 6(+1) e salva CSVs compatíveis com nosso treino baseline.

from datasets import load_dataset
import pandas as pd

# Lista oficial das 28 classes do GoEmotions (27 + neutral)
GOEMOTIONS_LABELS = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion",
    "curiosity","desire","disappointment","disapproval","disgust","embarrassment",
    "excitement","fear","gratitude","grief","joy","love","nervousness","optimism",
    "pride","realization","relief","remorse","sadness","surprise","neutral"
]

# Mapeamento (ajustável) GoEmotions -> Ekman 6(+1)
EK_MAP = {
    "alegria": {
        "admiration","amusement","approval","excitement","gratitude","joy","love","optimism","pride","relief"
    },
    "tristeza": {
        "sadness","disappointment","remorse","embarrassment","grief"
    },
    "raiva": {
        "anger","annoyance","disapproval"
    },
    "medo": {
        "fear","nervousness"
    },
    "nojo": {
        "disgust"
    },
    "surpresa": {
        "surprise","realization"
    },
    # "desprezo": {"contempt"}  # GoEmotions não tem "contempt"; se preferir, pode mover 'disapproval' para cá.
}
EK_ORDER = ["alegria","tristeza","raiva","medo","nojo","surpresa"]  # acrescente "desprezo" se mapear

def get_label_column_and_names(ds_train):
    """Detecta se o dataset tem 'labels' (multi) ou 'label' (single) e retorna (coluna, nomes)."""
    feats = ds_train.features
    if "labels" in feats:
        # multi-rótulo: cada exemplo tem uma lista de índices
        try:
            names = feats["labels"].feature.names
        except Exception:
            names = GOEMOTIONS_LABELS
        return "labels", list(names)
    elif "label" in feats:
        # rótulo único: um índice por exemplo
        try:
            names = feats["label"].names
        except Exception:
            names = GOEMOTIONS_LABELS
        return "label", list(names)
    else:
        # fallback extremo (incomum)
        return None, GOEMOTIONS_LABELS

def map_to_ekman(example, label_col, label_names):
    # extrai os nomes dos rótulos presentes no exemplo
    if label_col == "labels":   # multi
        labs = [label_names[i] for i in example["labels"]]
    elif label_col == "label":  # single
        labs = [label_names[example["label"]]]
    else:
        return {"ekman": None}

    # remove 'neutral'
    labs = [l for l in labs if l != "neutral"]
    if not labs:
        return {"ekman": None}

    # mapeia para buckets Ekman
    hits = set()
    for l in labs:
        for ek, bucket in EK_MAP.items():
            if l in bucket:
                hits.add(ek)
    if not hits:
        return {"ekman": None}

    # regra simples p/ single-label final: prioriza ordem EK_ORDER
    for ek in EK_ORDER:
        if ek in hits:
            return {"ekman": ek}
    return {"ekman": next(iter(hits))}

def main():
    # Tenta carregar a config padrão (costuma ser 'raw'); se quiser, passe outro nome.
    ds = load_dataset("go_emotions")  # splits: train / validation / test
    label_col, label_names = get_label_column_and_names(ds["train"])
    if label_col is None:
        raise RuntimeError(f"Não encontrei colunas de rótulo ('labels' ou 'label'). Colunas disponíveis: {list(ds['train'].features.keys())}")

    mapped = {}
    for split in ds.keys():
        tmp = ds[split].map(lambda ex: map_to_ekman(ex, label_col, label_names))
        tmp = tmp.filter(lambda x: x["ekman"] is not None and isinstance(x["text"], str) and len(x["text"].strip())>0)
        mapped[split] = tmp

    # DataFrames
    df_train = pd.DataFrame({"text": mapped["train"]["text"], "label": mapped["train"]["ekman"]})
    df_val   = pd.DataFrame({"text": mapped["validation"]["text"], "label": mapped["validation"]["ekman"]})
    df_test  = pd.DataFrame({"text": mapped["test"]["text"], "label": mapped["test"]["ekman"]})

    # Salvar CSVs
    df_train.to_csv("training/goemotions_ekman_train.csv", index=False)
    df_val.to_csv("training/goemotions_ekman_val.csv", index=False)
    df_test.to_csv("training/goemotions_ekman_test.csv", index=False)

    print("Salvo:")
    print(" - training/goemotions_ekman_train.csv")
    print(" - training/goemotions_ekman_val.csv")
    print(" - training/goemotions_ekman_test.csv")
    print("\nDistribuição (train):")
    print(df_train["label"].value_counts())

if __name__ == "__main__":
    main()
