from sqlalchemy import Column, BigInteger, Integer, SmallInteger, String, Text, Enum, DECIMAL, TIMESTAMP, ForeignKey, UniqueConstraint, Index
from sqlalchemy.orm import relationship
from .db import Base

class Document(Base):
    __tablename__ = "documents"
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    source = Column(String(40), nullable=False)
    external_id = Column(String(40), nullable=True)
    text = Column(Text, nullable=False)
    lang = Column(String(10), nullable=True)
    created_at = Column(TIMESTAMP)

class Label(Base):
    __tablename__ = "labels"
    id = Column(SmallInteger, primary_key=True)
    name = Column(String(20), unique=True, nullable=False)

class Annotation(Base):
    __tablename__ = "annotations"
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    document_id = Column(BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    label_id = Column(SmallInteger, ForeignKey("labels.id"), nullable=False)
    annotator = Column(String(64))
    confidence = Column(DECIMAL(5,4))
    split = Column(Enum("train", "val", "test", name="split_enum"))
    created_at = Column(TIMESTAMP)

class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    model_version = Column(String(50), nullable=False)
    document_id = Column(BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    label_id = Column(SmallInteger, ForeignKey("labels.id"), nullable=False)
    prob = Column(DECIMAL(5,4), nullable=False)
    created_at = Column(TIMESTAMP)
    __table_args__ = (UniqueConstraint("model_version", "document_id", name="uq_pred_top1"),
                      Index("idx_pred_model","model_version"),)

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    document_id = Column(BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    user_label = Column(SmallInteger)
    notes = Column(String(255))
    created_at = Column(TIMESTAMP)
    __table_args__ = (Index("idx_fb_doc","document_id"),)
