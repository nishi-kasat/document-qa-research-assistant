"""
Trains the agent's intent-routing classifier.

This is a small DistilBERT-architecture transformer (`transformers.DistilBertForSequenceClassification`)
trained FROM SCRATCH (randomly initialized, no pretrained checkpoint download) on the synthetic
dataset in data/intent_training_data.json, using a WordPiece tokenizer also trained from scratch on
the same corpus (`tokenizers` library). This keeps the whole pipeline runnable with no network access
and no HuggingFace Hub download, while still genuinely exercising PyTorch (manual training loop,
autograd, optimizer step) and the Hugging Face `transformers` model/config/tokenizer APIs.

Experiment tracking: every run is logged to both MLflow (local file store under ./mlruns, no server
needed) and Weights & Biases. W&B defaults to offline mode (logs saved locally under ./wandb) unless
a WANDB_API_KEY is set in the environment, in which case it syncs to your W&B account.

Usage:
    python scripts/train_intent_classifier.py
    WANDB_API_KEY=... python scripts/train_intent_classifier.py   # to sync to your W&B account
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
    PreTrainedTokenizerFast,
)

import mlflow
import wandb

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "intent_training_data.json"
MODEL_DIR = ROOT / "models" / "intent_classifier"
METRICS_PATH = ROOT / "models" / "intent_classifier_metrics.json"

SEED = 42
MAX_LEN = 32
VOCAB_SIZE = 2000
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_HEADS = 4
BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 3e-4


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class IntentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def train_tokenizer(texts, vocab_size=VOCAB_SIZE):
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", tokenizer.token_to_id("[CLS]")),
            ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ],
    )
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token="[MASK]",
    )
    return fast_tokenizer


def main():
    set_seed(SEED)

    examples = json.loads(DATA_PATH.read_text())
    texts = [ex["text"] for ex in examples]
    raw_labels = [ex["label"] for ex in examples]
    label_names = sorted(set(raw_labels))
    label2id = {name: i for i, name in enumerate(label_names)}
    id2label = {i: name for name, i in label2id.items()}
    labels = [label2id[l] for l in raw_labels]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    tokenizer = train_tokenizer(train_texts)

    def encode(batch_texts):
        enc = tokenizer(
            batch_texts, truncation=True, padding="max_length", max_length=MAX_LEN
        )
        return enc

    train_enc = encode(train_texts)
    val_enc = encode(val_texts)
    train_ds = IntentDataset(train_enc, train_labels)
    val_ds = IntentDataset(val_enc, val_labels)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    config = DistilBertConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=MAX_LEN + 8,
        n_layers=NUM_LAYERS,
        n_heads=NUM_HEADS,
        dim=HIDDEN_SIZE,
        hidden_dim=HIDDEN_SIZE * 4,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )
    model = DistilBertForSequenceClassification(config)  # random init, no pretrained download
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    n_params = sum(p.numel() for p in model.parameters())

    wandb_mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    wandb.init(
        project="document-qa-agent-intent-classifier",
        mode=wandb_mode,
        config={
            "vocab_size": tokenizer.vocab_size,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "num_params": n_params,
            "train_examples": len(train_texts),
            "val_examples": len(val_texts),
        },
    )

    mlflow_db_path = ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
    mlflow.set_experiment("intent-classifier")

    start = time.time()
    with mlflow.start_run(run_name="distilbert-from-scratch"):
        mlflow.log_params({
            "vocab_size": tokenizer.vocab_size,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "num_params": n_params,
        })

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch["labels"].size(0)
            train_loss = total_loss / len(train_ds)

            model.eval()
            val_loss_total = 0.0
            all_preds, all_true = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**batch)
                    val_loss_total += outputs.loss.item() * batch["labels"].size(0)
                    preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
                    all_preds.extend(preds.tolist())
                    all_true.extend(batch["labels"].cpu().numpy().tolist())
            val_loss = val_loss_total / len(val_ds)
            val_acc = accuracy_score(all_true, all_preds)
            val_f1 = f1_score(all_true, all_preds, average="macro")

            print(
                f"epoch {epoch:2d}/{EPOCHS}  train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_macro_f1={val_f1:.4f}"
            )
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                },
                step=epoch,
            )
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                }
            )

        train_time = time.time() - start
        report = classification_report(
            all_true, all_preds, target_names=[id2label[i] for i in range(len(label_names))],
            output_dict=True, zero_division=0,
        )
        mlflow.log_metric("train_time_seconds", train_time)
        mlflow.log_dict(report, "final_classification_report.json")
        wandb.log({"train_time_seconds": train_time})

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
        mlflow.log_artifacts(str(MODEL_DIR), artifact_path="model")

        summary = {
            "final_val_accuracy": val_acc,
            "final_val_macro_f1": val_f1,
            "final_train_loss": train_loss,
            "final_val_loss": val_loss,
            "num_params": n_params,
            "train_time_seconds": round(train_time, 2),
            "epochs": EPOCHS,
            "train_examples": len(train_texts),
            "val_examples": len(val_texts),
            "label_names": label_names,
            "classification_report": report,
            "mlflow_tracking_uri": f"sqlite:///{mlflow_db_path}",
            "wandb_mode": wandb_mode,
        }
        METRICS_PATH.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved model to {MODEL_DIR}")
        print(f"Saved metrics summary to {METRICS_PATH}")

    wandb.finish()


if __name__ == "__main__":
    main()
