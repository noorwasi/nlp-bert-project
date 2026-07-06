import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from datasets import Dataset

# ══════════════════════════════════════════════════════
# Fine-Tuning Run 3 — zt_train_3 → zt_test_3
# ══════════════════════════════════════════════════════

TRAIN_FILE = "zt_train_3.csv"
TEST_FILE  = "zt_test_3.csv"
RUN_NAME   = "run_3"

# ── Load data ─────────────────────────────────────────
df_train = pd.read_csv(TRAIN_FILE)
df_test  = pd.read_csv(TEST_FILE)

# convert labels: positive → 1, negative → 0
df_train["label"] = df_train["sentiment"].map({"positive": 1, "negative": 0})
df_test["label"]  = df_test["sentiment"].map({"positive": 1, "negative": 0})

print(f"Train: {len(df_train)} | Test: {len(df_test)}")

# ── Convert to HuggingFace Dataset ────────────────────
train_dataset = Dataset.from_pandas(df_train[["review", "label"]])
test_dataset  = Dataset.from_pandas(df_test[["review", "label"]])

# ── Load tokenizer and model ──────────────────────────
MODEL_NAME = "DeepAxion/distilbert-imdb-sentiment"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# move model to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)
print(f"Model loaded on: {device}")

# ── Tokenize datasets ────────────────────────────────
def tokenize_function(examples):
    return tokenizer(
        examples["review"],
        padding="max_length",
        truncation=True,
        max_length=256
    )

train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset  = test_dataset.map(tokenize_function, batched=True)

# set format for PyTorch
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

# ── Training arguments ────────────────────────────────
training_args = TrainingArguments(
    output_dir=f"./results_{RUN_NAME}",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    warmup_steps=100,
    weight_decay=0.01,
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
)

# ── Metrics function ──────────────────────────────────
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = predictions.argmax(axis=-1)

    TP = sum(1 for t, p in zip(labels, preds) if t == 1 and p == 1)
    TN = sum(1 for t, p in zip(labels, preds) if t == 0 and p == 0)
    FP = sum(1 for t, p in zip(labels, preds) if t == 0 and p == 1)
    FN = sum(1 for t, p in zip(labels, preds) if t == 1 and p == 0)

    accuracy  = (TP + TN) / len(labels) if len(labels) > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy":  accuracy,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    }

# ── Train ─────────────────────────────────────────────
print(f"\nStarting fine-tuning on {TRAIN_FILE}...")
print("This should take 10 to 20 minutes on T4 GPU...")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

# ── Final evaluation ──────────────────────────────────
print("\n" + "=" * 50)
print(f"RESULTS — {RUN_NAME} ({TRAIN_FILE} → {TEST_FILE})")
print("=" * 50)

results = trainer.evaluate()

print(f"TP        = {results['eval_TP']:.0f}")
print(f"TN        = {results['eval_TN']:.0f}")
print(f"FP        = {results['eval_FP']:.0f}")
print(f"FN        = {results['eval_FN']:.0f}")
print(f"Accuracy  = {results['eval_accuracy']:.4f}")
print(f"Precision = {results['eval_precision']:.4f}")
print(f"Recall    = {results['eval_recall']:.4f}")
print(f"F1 Score  = {results['eval_f1']:.4f}")

# ── Compare with Wasi's baseline ──────────────────────
print("\n" + "=" * 50)
print("COMPARISON — Zuhair Test2 Baseline vs Fine-Tuned")
print("=" * 50)
print(f"              Zuhair Test2 (FT)    Zuhair (FT)")
print(f"F1 Score      0.8544          {results['eval_f1']:.4f}")
print(f"Accuracy      0.8555          {results['eval_accuracy']:.4f}")
print(f"Precision     0.8612          {results['eval_precision']:.4f}")
print(f"Recall        0.8477          {results['eval_recall']:.4f}")