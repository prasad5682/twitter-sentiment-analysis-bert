from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd
import numpy as np
import json
import os

MODEL_NAME = "distilbert-base-uncased"

print("Loading dataset...")

train_df = pd.read_csv("data/processed/train.csv")
test_df = pd.read_csv("data/processed/test.csv")

# Use smaller dataset for faster training
train_df = train_df.sample(5000, random_state=42)
test_df = test_df.sample(1000, random_state=42)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=256
    )

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset = train_dataset.remove_columns(["text"])
test_dataset = test_dataset.remove_columns(["text"])

train_dataset.set_format("torch")
test_dataset.set_format("torch")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary"
    )

    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    weight_decay=0.01
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

print("Training Started...")

trainer.train()

print("Evaluating Model...")

metrics = trainer.evaluate()

os.makedirs("model_output", exist_ok=True)

model.save_pretrained("model_output")
tokenizer.save_pretrained("model_output")

results = {
    "accuracy": float(metrics["eval_accuracy"]),
    "precision": float(metrics["eval_precision"]),
    "recall": float(metrics["eval_recall"]),
    "f1_score": float(metrics["eval_f1"])
}

os.makedirs("results", exist_ok=True)

with open("results/metrics.json", "w") as f:
    json.dump(results, f, indent=4)

run_summary = {
    "hyperparameters": {
        "model_name": MODEL_NAME,
        "learning_rate": 2e-5,
        "batch_size": 8,
        "num_epochs": 1
    },
    "final_metrics": {
        "accuracy": float(metrics["eval_accuracy"]),
        "f1_score": float(metrics["eval_f1"])
    }
}

with open("results/run_summary.json", "w") as f:
    json.dump(run_summary, f, indent=4)

print("Training Completed Successfully!")
print("Model saved to model_output/")