# tools/make_seeds.py
from pathlib import Path
import pandas as pd
import random

nojo_syn = [
  "disgusting","disgusted","revolting","repulsive","gross","vile","filthy",
  "nauseating","sickening","nasty","foul","putrid","vomit-inducing","abhorrent"
]
nojo_pat = [
  "That was {w}.","The smell is {w}.","This looks {w}.","I feel {w} just thinking about it.",
  "It’s absolutely {w}.","Utterly {w}.","The scene was {w} to watch.","It made me feel {w}.",
  "I almost gagged; it’s {w}.","Their behavior is {w}."
]

desp_syn = [
  "contempt","disdain","pathetic","beneath me","ridiculous","beneath consideration",
  "not worth my time","laughable","despicable","scorn","low regard","worthless"
]
desp_pat = [
  "I have nothing but {w} for that.","That’s {w}.","It’s simply {w}.",
  "Those people are {w}.","I hold them in {w}.","Spare me; it’s {w}.",
  "This is {w}; I won’t bother.","Their effort is {w}.","I feel only {w} for this.",
  "It’s beneath me — truly {w}."
]

def expand(pats, syns, n):
  out=[]
  for _ in range(n):
    w = random.choice(syns)
    s = random.choice(pats).format(w=w)
    out.append(s)
  return out

nojo = expand(nojo_pat,nojo_syn,150)
desp = expand(desp_pat,desp_syn,150)

rows = []
rows += [{"text":t,"label":"nojo"} for t in nojo]
rows += [{"text":t,"label":"desprezo"} for t in desp]

out = Path("training/extra_nojo_desprezo.csv")
pd.DataFrame(rows).to_csv(out,index=False)
print(f"[OK] Gerado {out} com {len(rows)} linhas.")
