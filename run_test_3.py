import pandas as pd
from transformers import pipeline

# ══════════════════════════════════════════════════════
# Run 3 — DistilBERT on test_3.csv (baseline, no improvements)
# Model: DeepAxion/distilbert-imdb-sentiment
# Purpose: confirm F1 stability across all 3 test sets
# ══════════════════════════════════════════════════════

# ── Load test set ─────────────────────────────────────
df = pd.read_csv("test_3.csv")
print("Run 3 — test_3.csv (baseline)")
print("========")
print(f"Dataset loaded : {df.shape}")
print(f"positive       : {len(df[df['sentiment'] == 'positive'])}")
print(f"negative       : {len(df[df['sentiment'] == 'negative'])}")

# ── Load model ────────────────────────────────────────
print("\nLoading model...")
classifier = pipeline(
    "sentiment-analysis",
    model="DeepAxion/distilbert-imdb-sentiment"
)
print("Model loaded")

# ── Run predictions ───────────────────────────────────
print("\nRunning predictions on 15,000 reviews...")

y_true  = []
y_pred  = []
y_score = []

for i, row in df.iterrows():
    review     = str(row["review"])[:512]
    true_label = row["sentiment"]
    result     = classifier(review)[0]
    pred_label = result["label"].lower()
    confidence = result["score"]

    y_true.append(true_label)
    y_pred.append(pred_label)
    y_score.append(confidence)

    if (i + 1) % 1000 == 0:
        print(f"  Processed {i + 1} / 15000")

print("\nAll predictions done")

# ── Save predictions ──────────────────────────────────
df["predicted"]  = y_pred
df["confidence"] = y_score
df.to_csv("rt_predictions_test3.csv", index=False)

# ── Evaluation ────────────────────────────────────────
class EvaluationMetrics:

    def confusion_matrix(self, y_true, y_pred):
        TP = 0
        TN = 0
        FP = 0
        FN = 0
        for t, p in zip(y_true, y_pred):
            if t == "positive" and p == "positive":
                TP += 1
            if t == "negative" and p == "negative":
                TN += 1
            if t == "negative" and p == "positive":
                FP += 1
            if t == "positive" and p == "negative":
                FN += 1
        return TP, TN, FP, FN

    def accuracy(self, y_true, y_pred):
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        return correct / len(y_true)

    def precision(self, y_true, y_pred):
        TP = sum(1 for t, p in zip(y_true, y_pred) if t == "positive" and p == "positive")
        FP = sum(1 for t, p in zip(y_true, y_pred) if t == "negative" and p == "positive")
        if (TP + FP) == 0:
            return 0.0
        return TP / (TP + FP)

    def recall(self, y_true, y_pred):
        TP = sum(1 for t, p in zip(y_true, y_pred) if t == "positive" and p == "positive")
        FN = sum(1 for t, p in zip(y_true, y_pred) if t == "positive" and p == "negative")
        if (TP + FN) == 0:
            return 0.0
        return TP / (TP + FN)

    def f1_score(self, y_true, y_pred):
        p = self.precision(y_true, y_pred)
        r = self.recall(y_true, y_pred)
        if (p + r) == 0:
            return 0.0
        return (2 * p * r) / (p + r)


ev = EvaluationMetrics()
TP, TN, FP, FN = ev.confusion_matrix(y_true, y_pred)

print("\n" + "=" * 50)
print("RESULTS — Run 3 (test_3.csv)")
print("=" * 50)
print(f"TP = {TP}")
print(f"TN = {TN}")
print(f"FP = {FP}")
print(f"FN = {FN}")
print(f"\nAccuracy  = {ev.accuracy(y_true, y_pred):.4f}")
print(f"Precision = {ev.precision(y_true, y_pred):.4f}")
print(f"Recall    = {ev.recall(y_true, y_pred):.4f}")
print(f"F1 Score  = {ev.f1_score(y_true, y_pred):.4f}")

# ── Cross-run comparison ──────────────────────────────
print("\n" + "=" * 50)
print("STABILITY CHECK — All 3 Runs")
print("=" * 50)
print(f"                test_1    test_2    test_3")
print(f"Accuracy        0.8200    0.8178    {ev.accuracy(y_true, y_pred):.4f}")
print(f"Precision       0.8000    0.8066    {ev.precision(y_true, y_pred):.4f}")
print(f"Recall          0.8400    0.8360    {ev.recall(y_true, y_pred):.4f}")
print(f"F1 Score        0.8200    0.8211    {ev.f1_score(y_true, y_pred):.4f}")

# ── Error breakdown ───────────────────────────────────
wrong = df[df["sentiment"] != df["predicted"]].copy()

print(f"\nTotal wrong                    = {len(wrong)}")
print(f"High confidence wrong (>0.9)   = {len(wrong[wrong['confidence'] > 0.9])}")
print(f"Low confidence wrong  (<0.6)   = {len(wrong[wrong['confidence'] < 0.6])}")
print(f"Average confidence on wrong    = {wrong['confidence'].mean():.3f}")

# ── Save wrong predictions ────────────────────────────
wrong.to_csv("rt_wrong_predictions_test3.csv", index=False)
print(f"\nWrong predictions saved as rt_wrong_predictions_test3.csv")