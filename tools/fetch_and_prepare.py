# tools/fetch_and_prepare.py
import argparse
from collections import Counter
from pathlib import Path
import random
import re
import pandas as pd

try:
    from datasets import load_dataset
    HAVE_DATASETS = True
except Exception:
    HAVE_DATASETS = False

random.seed(42)

# --- léxico para restringir "desprezo" (evitar falsos-positivos de disapproval) ---
CONTEMPT_PT_RE = re.compile(
    r"\b(desprezo|desdenh|desd[ée]m|desprezív\w+|pat[eé]tico|rid[ií]culo|esc[óo]ria|lixo|vergonha\s+alheia)\b",
    re.I
)
CONTEMPT_EN_RE = re.compile(
    r"\b(contempt|despis(e|ed)|disdain(ful)?|despicable|pathetic|worthless|scum|trash)\b",
    re.I
)
DISAGREE_RE = re.compile(
    r"\b(disagree|i\s+don'?t\s+agree|n[ãa]o\s+concordo|discordo|i\s+don'?t\s+approve)\b",
    re.I
)

# ---------- Mapeamento GoEmotions -> Ekman 6+1 ----------
GO_TO_EKMAN = {
    # alegria
    "joy":"alegria","amusement":"alegria","excitement":"alegria","love":"alegria",
    "optimism":"alegria","pride":"alegria","relief":"alegria","admiration":"alegria","gratitude":"alegria",
    # tristeza
    "sadness":"tristeza","grief":"tristeza","disappointment":"tristeza","remorse":"tristeza","embarrassment":"tristeza",
    # raiva
    "anger":"raiva","annoyance":"raiva",
    # medo
    "fear":"medo","nervousness":"medo",
    # nojo
    "disgust":"nojo",
    # surpresa (mantida sem "realization" para reduzir ruído)
    "surprise":"surpresa",
    # OBS: "disapproval" NÃO é mapeado aqui — tratamos na função abaixo
    # outros não mapeados
    "neutral": None, "curiosity": None, "confusion": None, "desire": None, "caring": None, "approval": None
}

PRIORITY = ["nojo","desprezo","raiva","tristeza","medo","surpresa","alegria"]

def reduce_goemotions_row(text: str, label_indices: list[int], label_names: list[str]):
    names = [label_names[i] for i in label_indices]

    # regra especial p/ "disapproval": só vira "desprezo" se léxico forte aparecer
    if "disapproval" in names:
        has_contempt = CONTEMPT_PT_RE.search(text) or CONTEMPT_EN_RE.search(text)
        if has_contempt:
            return {"text": text, "label": "desprezo"}
        # discordância simples mapeia melhor para raiva do que para desprezo
        if DISAGREE_RE.search(text):
            return {"text": text, "label": "raiva"}
        # caso contrário, remove "disapproval" para não inflar desprezo
        names = [n for n in names if n != "disapproval"]

    ek = set()
    for n in names:
        m = GO_TO_EKMAN.get(n)
        if m:
            ek.add(m)

    for p in PRIORITY:
        if p in ek:
            return {"text": text, "label": p}
    return None

def load_goemotions_df() -> pd.DataFrame:
    if not HAVE_DATASETS:
        raise RuntimeError("Instale: pip install datasets==2.19.0")
    ds = load_dataset("go_emotions")
    label_names = ds["train"].features["labels"].feature.names
    rows = []
    for split in ["train","validation","test"]:
        for ex in ds[split]:
            r = reduce_goemotions_row(ex["text"], ex["labels"], label_names)
            if r: rows.append(r)
    return pd.DataFrame(rows)

def load_csv_ekman(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV não encontrado: {path}")
    df = pd.read_csv(p)
    cols = [c.lower() for c in df.columns]
    df.columns = cols
    if not {"text","label"}.issubset(set(cols)):
        raise KeyError(f"CSV {path} precisa ter colunas 'text' e 'label'.")
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df.dropna(subset=["text","label"])
    df = df[df["text"].str.strip() != ""]
    # mínimo de tamanho + dedup p/ reduzir ruído
    df = df[df["text"].str.len() >= 15]
    df = df.drop_duplicates(subset=["text"])
    return df[["text","label"]]

def balance_minmax(df: pd.DataFrame, min_per: int, max_per: int) -> pd.DataFrame:
    frames = []
    labels = ["alegria","tristeza","raiva","medo","nojo","surpresa","desprezo"]
    for lab in labels:
        g = df[df["label"] == lab]
        if len(g) == 0:
            print(f"[ALERTA] Sem exemplos para {lab}.")
            continue
        if len(g) < min_per:
            extra = g.sample(n=(min_per - len(g)), replace=True, random_state=42)
            g = pd.concat([g, extra], ignore_index=True)
        if len(g) > max_per:
            g = g.sample(n=max_per, replace=False, random_state=42)
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    out = out.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", type=str, default="goemotions",
                    help="Fontes: goemotions,dair,local (vírgula)")
    ap.add_argument("--dair-csv", type=str, default="", help="CSV Ekman (text,label)")
    ap.add_argument("--local-csv", type=str, default="", help="Outro CSV Ekman (text,label)")
    ap.add_argument("--min-per-label", type=int, default=800)
    ap.add_argument("--max-per-label", type=int, default=5000)
    ap.add_argument("--out", type=str, default="training/data_balanced.csv")
    args = ap.parse_args()

    include = [x.strip().lower() for x in args.include.split(",") if x.strip()]
    frames = []

    if "goemotions" in include:
        print("[INFO] Carregando GoEmotions…")
        df_go = load_goemotions_df()
        print("[OK] GoEmotions:", Counter(df_go["label"]))
        frames.append(df_go)

    if "dair" in include and args.dair_csv:
        print(f"[INFO] Lendo DAIR CSV: {args.dair_csv}")
        df_dair = load_csv_ekman(args.dair_csv)
        print("[OK] DAIR:", Counter(df_dair["label"]))
        frames.append(df_dair)

    if "local" in include and args.local_csv:
        print(f"[INFO] Lendo CSV local: {args.local_csv}")
        df_local = load_csv_ekman(args.local_csv)
        print("[OK] Local:", Counter(df_local["label"]))
        frames.append(df_local)

    if not frames:
        raise RuntimeError("Nenhuma fonte selecionada. Use --include goemotions[,dair,local] ...")

    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].str.strip().str.lower()
    df = df.dropna(subset=["text","label"])
    df = df[df["text"].str.strip() != ""]
    df = df[df["text"].str.len() >= 15]
    df = df.drop_duplicates(subset=["text"])
    print("[INFO] Contagem antes:", Counter(df["label"]))

    df_bal = balance_minmax(df, min_per=args.min_per_label, max_per=args.max_per_label)
    print("[INFO] Contagem depois:", Counter(df_bal["label"]))

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df_bal.to_csv(outp, index=False, encoding="utf-8")
    print("[OK] Salvo em:", outp.as_posix())

if __name__ == "__main__":
    main()
