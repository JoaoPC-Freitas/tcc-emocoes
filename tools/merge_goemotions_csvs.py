# tools/merge_goemotions_csvs.py
# Une os 3 CSVs gerados pelo prepare_goemotions em um único
# training/data_sample.csv no formato text,label.
# Uso:
#   python tools/merge_goemotions_csvs.py
#   python tools/merge_goemotions_csvs.py --max-per-label 5000 --shuffle

import pandas as pd
from pathlib import Path
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-label", type=int, default=None,
                    help="Limite opcional de amostras por rótulo (downsampling).")
    ap.add_argument("--shuffle", action="store_true",
                    help="Embaralhar linhas antes de salvar.")
    args = ap.parse_args()

    base = Path(__file__).resolve().parents[1] / "training"
    files = [
        "goemotions_ekman_train.csv",
        "goemotions_ekman_val.csv",
        "goemotions_ekman_test.csv",
    ]

    dfs = []
    for fn in files:
        fp = base / fn
        if not fp.exists():
            raise SystemExit(f"Arquivo não encontrado: {fp}. Rode 'python tools/prepare_goemotions.py' antes.")
        df = pd.read_csv(fp)[["text", "label"]].dropna()
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    if args.max_per_label is not None:
        # downsample por rótulo (opcional)
        df = df.groupby("label", group_keys=False).apply(lambda g: g.head(args.max_per_label))

    if args.shuffle:
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    out = base / "data_sample.csv"
    df.to_csv(out, index=False)
    print(f"[OK] Salvo {len(df)} linhas em: {out}")
    print(df["label"].value_counts())

if __name__ == "__main__":
    main()
