# TCC Emoções — Starter (MySQL + FastAPI + Baseline)

**Objetivo**: Classificar textos em **emoções 6(+1)** do Ekman e expor via API.

## 1) Preparar ambiente
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## 2) Subir MySQL (opcional para começar)
```bash
docker compose up -d db adminer
# Adminer em http://localhost:8080 (user: tccuser / pass: tccpass / db: tcc)
# Execute o SQL:
mysql -h 127.0.0.1 -P 3306 -u root -prootpass tcc < sql/mysql_schema.sql
```

> A API roda mesmo **sem** conexão ao DB, mas recomenda-se preparar o banco.

## 3) Treinar baseline
```bash
python training/train_baseline.py
# Os artefatos vão para ./models/baseline-tfidf-logreg/
```

## 4) Rodar a API
```bash
uvicorn app.main:app --reload
# Teste:
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"nada me anima"}'
```

**Resposta** (exemplo):
```json
{
  "label": "tristeza",
  "probs": {"alegria":0.01,"tristeza":0.82,"raiva":0.05,"medo":0.06,"nojo":0.03,"surpresa":0.02,"desprezo":0.01},
  "model_version": "baseline-tfidf-logreg",
  "routed": "auto"
}
```

## 5) Endpoints
- `GET /health`
- `POST /predict` → `{ "text": "..." }`
- `POST /feedback` → `{ "document_id":123, "correct_label":"raiva", "notes":"..." }`

## 6) Próximos passos
- Substituir o baseline por **SetFit** (poucos dados) ou **BERTimbau/XLM-R** (fine-tuning).
- Implementar gravação real de `predictions` e `feedback` no MySQL (via SQLAlchemy).
- Adicionar anonimização com spaCy no ETL.
- Exportar modelo para **ONNX** e medir latência.
```
