# app/normalize.py
import re

RE_SPACES = re.compile(r"\s+")
RE_REPEAT = re.compile(r"(.)\1{2,}")  # "soooo" -> "soo"
RE_URL = re.compile(r"https?://\S+")
RE_MENTION = re.compile(r"@\w+")
RE_HASHTAG = re.compile(r"#(\w+)")

SLANG = {
    "idk": "i do not know",
    "imo": "in my opinion",
    "imho": "in my opinion",
    "tbh": "to be honest",
    "irl": "in real life",
    "lmao": "laughing",
    "lol": "laughing",
    "rofl": "laughing",
    "omg": "oh my god",
    "wtf": "what the hell",
    "wth": "what the hell",
    "btw": "by the way",
    "imo": "in my opinion",
    "u": "you",
    "ur": "your",
    "thx": "thanks",
    "pls": "please",
    "plz": "please",
    "yuck": "disgusting",
    "ew": "disgusting",
    "ugh": "annoyed",
    "meh": "indifferent",  # não temos 'neutral', mas ajuda a deslocar alegria
}

NEG_FIX = {
    "can't": "can not",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
}

def normalize_text(text: str) -> str:
    t = text.lower()
    t = RE_URL.sub(" ", t)
    t = RE_MENTION.sub(" ", t)
    # hashtags -> palavras
    t = RE_HASHTAG.sub(lambda m: " " + m.group(1), t)

    # contrações negativas
    for k, v in NEG_FIX.items():
        t = t.replace(k, v)

    # normalizar gírias
    toks = re.findall(r"\w+|[^\w\s]", t)
    norm = []
    for tok in toks:
        if tok.isalpha():
            tok2 = RE_REPEAT.sub(r"\1\1", tok)  # comprime repetições
            norm.append(SLANG.get(tok2, tok2))
        else:
            norm.append(tok)
    t = " ".join(norm)

    # espaços
    t = RE_SPACES.sub(" ", t).strip()
    return t
