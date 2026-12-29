# training/train_transformer.py
import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "label"])
    return df


def main(args):
    data_path = args.data
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)

    # mapeia labels Ekman para ids
    labels = sorted(df["label"].unique())
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}
    df["label_id"] = df["label"].map(label2id)

    train_df, eval_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label_id"],
        random_state=42,
    )

    model_name = args.model_name  # ex: "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]])
    eval_ds = Dataset.from_pandas(eval_df[["text", "label_id"]])

    train_ds = train_ds.map(tokenize_fn, batched=True)
    eval_ds = eval_ds.map(tokenize_fn, batched=True)

    train_ds = train_ds.rename_column("label_id", "labels")
    eval_ds = eval_ds.rename_column("label_id", "labels")
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    eval_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    num_labels = len(labels)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # argumentos compatíveis com versões mais antigas do transformers
    args_tr = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=100,
        save_steps=1000,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        acc = (preds == labels).mean()
        return {"accuracy": float(acc)}

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # avalia no conjunto de validação
    metrics = trainer.evaluate()
    print("Validation metrics:", metrics)

    # salva modelo e tokenizer finais
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # salva mapeamentos de labels
    (out_dir / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Modelo salvo em", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="training/data_balanced.csv")
    parser.add_argument("--out_dir", default="models/ekman_transformer")
    parser.add_argument("--model_name", default="distilbert-base-uncased")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    main(args)
