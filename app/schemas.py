# app/schemas.py
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict

# ---------- Entradas ----------

class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, description="Texto livre para classificar")

class PredictBatchIn(BaseModel):
    text: str = Field(..., min_length=1, description="Texto completo; será dividido em frases")

class FeedbackIn(BaseModel):
    document_id: Optional[int] = Field(None, description="ID do documento salvo (quando houver)")
    correct_label: str = Field(..., description="Rótulo correto informado pelo humano")
    notes: Optional[str] = Field(None, description="Observações opcionais sobre o feedback")


# ---------- Saídas ----------

class PredictOut(BaseModel):
    # evita warning do pydantic com campo 'model_version'
    model_config = ConfigDict(protected_namespaces=())
    label: str
    probs: Dict[str, float]
    model_version: str
    routed: str  # "auto" ou "revisao"


class SentencePred(BaseModel):
    sentence: str
    label: str
    probs: Dict[str, float]


class PredictBatchOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    overall_label: str
    overall_probs: Dict[str, float]
    sentence_preds: List[SentencePred]
    model_version: str
    routed: str  # "auto" ou "revisao"
