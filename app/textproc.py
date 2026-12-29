import re

NEGATORS = {"not","never","nothing","no","cannot","can't","don't","doesn't","didn't","isn't","aren't","wasn't","weren't","won't","n't"}
PUNCT = re.compile(r"[.!?,;:]")

def neg_preprocess(text: str, window: int = 6) -> str:
    """
    Adiciona sufixo _NEG nos próximos 'window' tokens após um negador
    (até pontuação). Ex.: "not happy anymore" -> "not happy_NEG anymore_NEG"
    """
    toks = re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)
    out, neg, left = [], False, 0
    for t in toks:
        if PUNCT.fullmatch(t):
            neg, left = False, 0
            out.append(t); continue
        if t in NEGATORS:
            neg, left = True, window
            out.append(t); continue
        if neg and re.match(r"\w", t):
            out.append(f"{t}_NEG")
            left -= 1
            if left <= 0: neg = False
        else:
            out.append(t)
    return " ".join(out)
