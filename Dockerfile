FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# libs nativas úteis p/ numpy/scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gfortran libopenblas-dev liblapack-dev curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instala dependências primeiro (cache melhor)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o código e os modelos
COPY . .

# Pasta padrão dos artefatos (ajuste se for diferente)
ENV MODEL_DIR=models/ekman_baseline

EXPOSE 8000

# usa sh -c para permitir ${PORT} (Render/Railway/Cloud Run)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
