# app/main.py
from __future__ import annotations
import os, re, html, json
from pathlib import Path
from typing import Optional, List, Dict

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from app.predict_transformer import TransformerPredictor as Predictor, EMOTIONS
from app.reddit_client import fetch_subreddit_texts

predictor = Predictor()

app = FastAPI(title="TCC Emoções – Reddit (Ekman 6+1)")

# ----------------- Helpers -----------------
SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+|\n+")
EMO_COLORS = {
    "alegria":   "rgba(34,197,94,0.25)",
    "tristeza":  "rgba(59,130,246,0.25)",
    "raiva":     "rgba(239,68,68,0.25)",
    "medo":      "rgba(168,85,247,0.25)",
    "nojo":      "rgba(14,165,233,0.25)",
    "surpresa":  "rgba(245,158,11,0.25)",
    "desprezo":  "rgba(107,114,128,0.25)",
}

def make_sentence_highlight(text: str, thr: float = 0.45) -> tuple[str, str]:
    if not text:
        return "", ""
    parts = [s.strip() for s in re.split(SENT_SPLIT, text) if s.strip()]
    spans = []
    any_high = False
    best_idx, best_p, best_lbl = -1, -1.0, ""

    for idx, s in enumerate(parts):
        lbl, probs = predictor.predict(s)
        pmax = max(probs.values()) if probs else 0.0
        if pmax > best_p:
            best_p, best_idx, best_lbl = pmax, idx, lbl

        esc = html.escape(s)
        if pmax >= thr:
            any_high = True
            color = EMO_COLORS.get(lbl, "rgba(148,163,184,0.25)")
            spans.append(
                f'<span style="background:{color}; padding:2px 4px; border-radius:6px;" '
                f'title="{lbl}">{esc}</span>'
            )
        else:
            spans.append(esc)

    if not any_high and best_idx >= 0:
        lbl = best_lbl or "—"
        color = EMO_COLORS.get(lbl, "rgba(148,163,184,0.25)")
        spans[best_idx] = (
            f'<span style="background:{color}; padding:2px 4px; border-radius:6px;" '
            f'title="{lbl}">{spans[best_idx]}</span>'
        )

    html_out = "<p style='text-align:left; line-height:1.55;'>" + " ".join(spans) + "</p>"
    return html_out, (best_lbl or "")

def top_tokens_for_label(texts: List[str], label: str, k: int = 5) -> List[str]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
        X = vec.fit_transform(texts)
        means = X.mean(axis=0).A1
        idx = means.argsort()[::-1][: max(k, 5)]
        feats = vec.get_feature_names_out()
        return [feats[i] for i in idx][:k]
    except Exception:
        return []

# ----------------- Endpoints -----------------

@app.get("/", response_class=HTMLResponse)
def root():
    return HTMLResponse('<meta charset="utf-8"><p>OK. Vá para <a href="/ui">/ui</a>.</p>')

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/reddit/analyze_subreddit")
def reddit_analyze_subreddit(
    subreddit: str = Query(..., description="Nome do subreddit, ex.: autism"),
    posts: int = Query(20, ge=1, le=200),
    comments: int = Query(0, ge=0, le=200, description="Comentários por post (0=ignorar)"),
    sort: str = Query("hot", description="hot,new,top,rising,controversial"),
    time_filter: str = Query("day", description="hour,day,week,month,year,all (para top/controversial)"),
    example_label: Optional[str] = Query(None, description="Filtrar exemplos por emoção Ekman"),
    example_count: int = Query(5, ge=1, le=20),
    top_tokens_k: int = Query(5, ge=1, le=20),
    skip_stickies: bool = Query(True, description="Ignorar posts fixados/AutoModerator"),
):
    try:
        texts = fetch_subreddit_texts(
            subreddit=subreddit,
            limit_posts=posts,
            include_comments=(comments > 0),
            comments_per_post=comments,
            sort=sort,
            time_filter=time_filter,
            skip_stickies=skip_stickies,
            skip_automod=skip_stickies,
        )
        if not texts:
            return {"ok": False, "detail": "Nada coletado."}

        # agregadores
        agg = {e: 0.0 for e in EMOTIONS}   # média de probabilidades cruas (info extra)
        counts = {e: 0 for e in EMOTIONS}  # quantos posts caíram em cada emoção
        samples: List[Dict] = []
        all_preds: List[Dict] = []
        n = 0

        for t in texts:
            lbl, probs = predictor.predict(t)  # probs CRUAS; thresholds só no lbl
            pmax = max(probs.values()) if probs else 0.0

            # soma de probabilidades
            for k, v in probs.items():
                if k in agg:
                    agg[k] += float(v)

            # contagem de rótulo principal
            if lbl in counts:
                counts[lbl] += 1

            n += 1
            all_preds.append({"text": t, "label": lbl, "probs": probs, "pmax": pmax})
            if len(samples) < 5:
                samples.append({"label": lbl, "text": (t[:200] + "…") if len(t) > 200 else t})

        # média das probabilidades (apenas info complementar)
        for k in agg:
            agg[k] = agg[k] / max(1, n)

        # distribuição REAL de posts por emoção principal
        freq = {k: counts[k] / max(1, n) for k in counts}

        # emoção dominante pelo critério de frequência
        top_ek = max(freq, key=freq.get)

        # escolher texto para highlight
        cand = None
        if example_label and example_label.strip().lower() in EMOTIONS:
            wanted = example_label.strip().lower()
            subset = [x for x in all_preds if x["label"] == wanted]
            if subset:
                cand = max(subset, key=lambda x: x["pmax"])
        if cand is None:
            cand = max(all_preds, key=lambda x: x["pmax"])

        highlight_html, hl_label = make_sentence_highlight(cand["text"], thr=0.45)

        result: Dict[str, object] = {
            "ok": True,
            "source": f"r/{subreddit}",
            "n_items": n,
            "overall_label": top_ek,
            # termômetro agora usa frequência de posts por emoção:
            "overall_probs": freq,
            # média das probabilidades cruas (se quiser usar no futuro):
            "overall_scores": agg,
            "samples": samples,
            "highlight_html": highlight_html,
            "highlight_label": hl_label or cand["label"],
        }

        # bloco opcional: filtro por emoção + top palavras
        if example_label:
            wanted = example_label.strip().lower()
            if wanted in EMOTIONS:
                filtered = [x for x in all_preds if x["label"] == wanted]
                fex: List[Dict[str, str]] = []
                for x in filtered[:example_count]:
                    txt = x["text"]
                    fex.append({
                        "label": x["label"],
                        "text": (txt[:300] + "…") if len(txt) > 300 else txt,
                    })
                result["filtered_examples"] = fex
                result["top_tokens"] = (
                    top_tokens_for_label([x["text"] for x in filtered], wanted, k=top_tokens_k)
                    if filtered else []
                )
            else:
                result["filtered_examples"] = []
                result["top_tokens"] = []

        return result

    except Exception as e:
        return {"ok": False, "detail": f"Erro: {e}"}


# -------- UI (nova disposição: esquerda = parâmetros; direita = resultados) --------
@app.get("/ui", response_class=HTMLResponse)
def ui():
    html = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>TCC Emoções – Termômetro Reddit</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    :root { --w: 1180px; }
    body { font-family: ui-sans-serif, system-ui, Arial; margin: 24px; color: #111; background:#fafafa; }
    .page { max-width: var(--w); margin: 0 auto; }
    h1 { margin: 8px 0 20px; text-align:center; }

    .layout { display:grid; grid-template-columns: 360px 1fr; gap:16px; }
    @media (max-width: 980px){
      .layout { grid-template-columns: 1fr; }
    }

    .panel { border:1px solid #e5e7eb; border-radius:14px; padding:16px; background:#fff; }
    .panel h2 { margin: 0 0 10px; font-size: 16px; }
    .row { display:flex; gap:12px; flex-wrap:wrap; align-items:flex-start; }
    .control { display:flex; flex-direction:column; width:100%; }
    .control label { font-size:13px; color:#111; display:flex; align-items:center; gap:6px; }
    .control input, .control select, .control button { padding:8px 10px; font-size:14px; }
    .hint { font-size:12px; color:#6b7280; margin-top:4px; }

    .help { display:inline-flex; align-items:center; justify-content:center;
            width:16px; height:16px; border-radius:999px; background:#e5e7eb; color:#111;
            font-size:11px; cursor:default; position:relative; }
    .help::after {
      content: attr(data-tip);
      position:absolute; left:50%; transform:translateX(-50%); bottom:125%;
      background:#111; color:#fff; font-size:12px; padding:6px 8px; border-radius:8px;
      white-space:normal; width:220px; line-height:1.3; display:none; z-index:10;
      box-shadow:0 8px 20px rgba(0,0,0,0.15);
    }
    .help:hover::after { display:block; }

    .btn { padding:10px 12px; border:1px solid #111; background:#111; color:#fff; border-radius:10px; font-weight:600; cursor:pointer; }
    .btn:disabled { opacity:0.6; cursor:not-allowed; }

    .bar { height: 18px; background: #eee; border-radius: 9px; overflow:hidden; display:block; }
    .bar > div { height:100%; }
    .grid-wrap { display:flex; justify-content:center; }
    .grid { display:grid; grid-template-columns: 160px 1fr; gap:8px 14px; align-items:center; width:100%; max-width: 880px; text-align:left; margin: 0 auto; }
    .chip { display:inline-block; padding:2px 8px; border-radius: 999px; background:#f1f5f9; margin: 0 6px 6px 0; }
    .muted { color:#555; font-size:12px; }
    .ok { color: #065f46; }
    .err { color: #7f1d1d; }

    details.adv summary { cursor:pointer; font-weight:700; }
    details.adv { border-top:1px dashed #e5e7eb; margin-top:12px; padding-top:12px; }
  </style>
</head>
<body>
  <div class="page">
    <h1>Termômetro de Emoções – Reddit (Ekman 6+1)</h1>

    <div class="layout">
      <!-- LADO ESQUERDO: PARÂMETROS -->
      <div class="panel">
        <h2>Parâmetros</h2>

        <div class="control">
          <label for="subreddit">
            Subreddit
            <span class="help" data-tip="Digite apenas o nome do subreddit, sem o prefixo r/. Ex.: autism, brasil, askreddit.">i</span>
          </label>
          <input id="subreddit" placeholder="ex.: autism" title="Apenas o nome, sem r/ (ex.: autism)">
          <div class="hint">Apenas o nome do subreddit, <b>sem</b> “r/”.</div>
        </div>

        <div class="row" style="margin-top:10px">
          <div class="control">
            <label for="sort">
              Classificação
              <span class="help" data-tip="hot=news mais populares agora; new=mais recentes; top=melhores em um período; rising/controversial conforme atividade.">i</span>
            </label>
            <select id="sort" title="hot/new/top/rising/controversial">
              <option value="hot">hot</option>
              <option value="new">new</option>
              <option value="top">top</option>
              <option value="rising">rising</option>
              <option value="controversial">controversial</option>
            </select>
          </div>
          <div class="control">
            <label for="timef">
              Período
              <span class="help" data-tip="Usado para top/controversial (ex.: dia, semana, mês...). Para hot/new/rising, é ignorado.">i</span>
            </label>
            <select id="timef" title="Período (top/controversial)">
              <option value="hour">hour</option>
              <option value="day" selected>day</option>
              <option value="week">week</option>
              <option value="month">month</option>
              <option value="year">year</option>
              <option value="all">all</option>
            </select>
          </div>
        </div>

        <div class="row" style="margin-top:10px">
          <div class="control">
            <label for="posts">
              Posts
              <span class="help" data-tip="Quantidade de posts para coletar do subreddit. Máximo de 200 para não travar o modelo.">i</span>
            </label>
            <input id="posts" type="number" value="20" min="1" max="200" title="Quantidade de posts (máx. 200)">
            <div class="hint">Máx. 200 posts (limite por desempenho).</div>
          </div>
          <div class="control">
            <label for="comments">
              Comentários/post
              <span class="help" data-tip="Número de comentários a coletar por post (0 para não coletar comentários).">i</span>
            </label>
            <input id="comments" type="number" value="0" min="0" max="200" title="Comentários por post (máx. 200)">
          </div>
        </div>

        <div style="margin-top:14px">
          <button id="go" class="btn" title="Analisar o subreddit com os parâmetros indicados">Analisar</button>
        </div>

        <!-- DEFINIÇÕES AVANÇADAS -->
        <details class="adv" style="margin-top:14px">
          <summary>Definições avançadas</summary>

          <div class="row" style="margin-top:10px">
            <div class="control">
              <label for="filterLabel">
                Filtrar exemplos por emoção
                <span class="help" data-tip="Exibe exemplos apenas da emoção selecionada e calcula top palavras sobre esse subconjunto.">i</span>
              </label>
              <select id="filterLabel" title="Filtrar exemplos por emoção">
                <option value="">(sem filtro)</option>
                <option value="alegria">alegria</option>
                <option value="tristeza">tristeza</option>
                <option value="raiva">raiva</option>
                <option value="medo">medo</option>
                <option value="nojo">nojo</option>
                <option value="surpresa">surpresa</option>
                <option value="desprezo">desprezo</option>
              </select>
            </div>
            <div class="control">
              <label for="exCount">
                Qtd. de exemplos
                <span class="help" data-tip="Número máximo de exemplos textuais exibidos (após filtrar, se aplicável).">i</span>
              </label>
              <input id="exCount" type="number" value="5" min="1" max="20" title="Quantidade de exemplos">
            </div>
          </div>

          <div class="row" style="margin-top:10px">
            <div class="control">
              <label for="topK">
                Top palavras
                <span class="help" data-tip="Quantidade de termos mais informativos mostrados a partir do subconjunto filtrado.">i</span>
              </label>
              <input id="topK" type="number" value="5" min="1" max="20" title="Top palavras do subconjunto">
            </div>
            <div class="control">
              <label for="skipStickies">
                Ignorar fixados
                <span class="help" data-tip="Ao ativar, memorandos/anúncios fixados e AutoModerator são ignorados.">i</span>
              </label>
              <select id="skipStickies" title="Ignorar posts fixados/AutoModerator">
                <option value="1" selected>sim</option>
                <option value="0">não</option>
              </select>
            </div>
          </div>
        </details>
      </div>

      <!-- LADO DIREITO: RESULTADOS -->
      <div class="panel">
        <h2>Resultados</h2>

        <div id="status" class="panel" style="padding:12px; margin-bottom:12px;"></div>

        <div class="panel" style="padding:12px; margin-bottom:12px;">
          <div style="font-weight:700; margin-bottom:8px;">Termômetro</div>
          <div id="result"></div>
        </div>

        <div class="panel" style="padding:12px;">
          <div style="font-weight:700; margin-bottom:8px;">Highlight (amostra)</div>
          <div id="hl"></div>
        </div>
      </div>
    </div>
  </div>

<script>
function pct(x){ return (x*100).toFixed(1) + "%"; }
function colorFor(label){
  const m = {
    alegria:"#22c55e", tristeza:"#3b82f6", raiva:"#ef4444",
    medo:"#a855f7", nojo:"#0ea5e9", surpresa:"#f59e0b", desprezo:"#6b7280"
  };
  return m[label] || "#94a3b8";
}
function renderBar(dist){
  const total = Object.values(dist).reduce((a,b)=>a+b,0) || 1;
  const keys = ["alegria","tristeza","raiva","medo","nojo","surpresa","desprezo"].filter(k=>k in dist);
  const width = k => (dist[k]/total*100)+"%";
  return `<div class="bar">` +
    keys.map(k=>`<div style="width:${width(k)}; background:${colorFor(k)}; float:left" title="${k}: ${pct(dist[k])}"></div>`).join("") +
  `</div>`;
}

async function analyze(){
  const status = document.getElementById("status");
  const out = document.getElementById("result");
  const hl = document.getElementById("hl");
  out.innerHTML = "";
  hl.innerHTML = "";
  status.innerHTML = "<div class='muted'>Coletando e analisando…</div>";

  const subreddit = document.getElementById("subreddit").value.trim();
  if(!subreddit){
    status.innerHTML = '<div class="err">Informe um subreddit.</div>';
    return;
  }

  const postsEl = document.getElementById("posts");
  let posts = parseInt(postsEl.value || "20", 10);
  if (isNaN(posts) || posts < 1) posts = 20;
  if (posts > 200) {
    posts = 200;
    postsEl.value = "200";
  }

  const commentsEl = document.getElementById("comments");
  let comments = parseInt(commentsEl.value || "0", 10);
  if (isNaN(comments) || comments < 0) comments = 0;
  if (comments > 200) {
    comments = 200;
    commentsEl.value = "200";
  }

  const sort = document.getElementById("sort").value || "hot";
  const timef = document.getElementById("timef").value || "day";
  const filterLabel = document.getElementById("filterLabel").value || "";
  const exCount = parseInt(document.getElementById("exCount").value || "5", 10) || 5;
  const topK = parseInt(document.getElementById("topK").value || "5", 10) || 5;
  const skipStickies = document.getElementById("skipStickies").value === "1";

  const params = {
    subreddit,
    posts,
    comments,
    sort,
    time_filter: timef,
    example_label: filterLabel,
    example_count: exCount,
    top_tokens_k: topK,
    skip_stickies: skipStickies
  };
  const qs = new URLSearchParams(params);

  try {
    const r = await fetch("/reddit/analyze_subreddit?" + qs.toString());
    let payload = null;
    try {
      payload = await r.json();
    } catch (e) {
      payload = null;
    }

    if (!r.ok) {
      let msg = `Erro HTTP ${r.status}`;
      if (payload && payload.detail) {
        msg = typeof payload.detail === "string"
          ? payload.detail
          : JSON.stringify(payload.detail);
      }
      status.innerHTML = `<div class="err">${msg}</div>`;
      return;
    }

    const j = payload || {};
    if (!j.ok) {
      const msg = j.detail
        ? (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail))
        : "erro";
      status.innerHTML = `<div class="err">${msg}</div>`;
      return;
    }

    status.innerHTML = `
      <div class="ok">
        Fonte: <b>${j.source}</b> • Itens: ${j.n_items} • Rótulo: <b>${j.overall_label}</b>
      </div>`;

    const dist = j.overall_probs;
    const keys = ["alegria","tristeza","raiva","medo","nojo","surpresa","desprezo"].filter(k=>k in dist);

    let html = '<div class="grid-wrap"><div class="grid">';
    html += '<div><b>Distribuição</b></div><div>'+renderBar(dist)+'</div>';
    keys.forEach(k=>{
      html += `<div>${k}</div><div><div class="bar"><div style="width:${(dist[k]*100)}%; background:${colorFor(k)}"></div></div> <span class="muted">${pct(dist[k])}</span></div>`;
    });
    html += '</div></div>';

    if(j.samples && j.samples.length){
      html += '<div class="panel" style="text-align:left; margin-top:14px; padding:10px;">';
      html += '<div class="muted" style="margin-bottom:6px">Exemplos (sem filtro)</div>';
      j.samples.forEach(s=>{
        html += `<div class="chip">${s.label}</div> ${s.text}<br/>`;
      });
      html += '</div>';
    }

    if (filterLabel && (j.filtered_examples || j.top_tokens)) {
      html += '<div class="panel" style="text-align:left; margin-top:14px; padding:10px;">';
      html += `<div class="muted" style="margin-bottom:6px">Filtro: <b>${filterLabel}</b> • Top palavras: ${(j.top_tokens||[]).join(", ") || "—"}</div>`;
      if (j.filtered_examples && j.filtered_examples.length){
        j.filtered_examples.forEach(e=>{
          html += `<div class="chip">${e.label}</div> ${e.text}<br/>`;
        });
      } else {
        html += '<div class="muted">Sem exemplos nesta coleta.</div>';
      }
      html += '</div>';
    }

    out.innerHTML = html;

    if (j.highlight_html) {
      const c = colorFor(j.highlight_label || "");
      const chip = `<span class="chip" style="background:#f8fafc; border:1px solid ${c}">${j.highlight_label || "—"}</span>`;
      hl.innerHTML = `<div class="muted" style="margin-bottom:8px">Emoção do destaque: ${chip}</div>` + j.highlight_html;
    } else {
      hl.innerHTML = '<div class="muted">Sem highlight disponível.</div>';
    }
  } catch(e) {
    status.innerHTML = `<div class="err">Falha: ${e}</div>`;
  }
}
document.getElementById("go").addEventListener("click", analyze);
</script>
</body>
</html>
"""
    return HTMLResponse(html)
