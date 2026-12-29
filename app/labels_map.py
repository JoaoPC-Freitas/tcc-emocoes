# app/labels_map.py
# Lista oficial (27 + neutral) do GoEmotions:
GO28 = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion",
    "curiosity","desire","disappointment","disapproval","disgust","embarrassment",
    "excitement","fear","gratitude","grief","joy","love","nervousness","optimism",
    "pride","realization","relief","remorse","sadness","surprise","neutral"
]

# Macros Ekman (6 + “desprezo” via disapproval)
EKMAN = ["alegria","tristeza","raiva","medo","nojo","surpresa","desprezo"]

# Mapeamento Heurístico GoEmotions -> Ekman
# --- Mapping GoEmotions -> Ekman 6+1 ---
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
    # surpresa
    "surprise":"surpresa","realization":"surpresa",  # (opcional; pode remover se confundir surpresa)
    # desprezo (aproximação)
    "disapproval":"desprezo",
    # neutro e outros não mapeados
    "neutral": None, "curiosity": None, "confusion": None, "desire": None, "caring": None, "approval": None
}

PRIORITY = ["nojo","desprezo","raiva","tristeza","medo","surpresa","alegria"]

def reduce_goemotions_row(text: str, label_indices: list[int], label_names: list[str]):
    names = [label_names[i] for i in label_indices]
    ek = set()
    for n in names:
        m = GO_TO_EKMAN.get(n)
        if m: ek.add(m)
    # escolhe 1 rótulo por prioridade (evita sumir nojo/desprezo)
    for p in PRIORITY:
        if p in ek:
            return {"text": text, "label": p}
    return None

