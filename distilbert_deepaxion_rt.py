import pandas as pd

# ── Load predictions file ─────────────────────────────
df = pd.read_csv("rt_predictions.csv")

y_true = df["sentiment"].tolist()
y_pred = df["predicted"].tolist()

# ── Evaluation Class ──────────────────────────────────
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


# ── Run Evaluation ────────────────────────────────────
ev = EvaluationMetrics()

TP, TN, FP, FN = ev.confusion_matrix(y_true, y_pred)

print("Evaluation Results on Rotten Tomatoes Test Set")
print("========")
print(f"TP = {TP}")
print(f"TN = {TN}")
print(f"FP = {FP}")
print(f"FN = {FN}")

print("\nAccuracy")
print("========")
print(f"Accuracy  = {ev.accuracy(y_true, y_pred):.2f}")

print("\nPrecision")
print("========")
print(f"Precision = {ev.precision(y_true, y_pred):.2f}")

print("\nRecall")
print("========")
print(f"Recall    = {ev.recall(y_true, y_pred):.2f}")

print("\nF1 Score")
print("========")
print(f"F1 Score  = {ev.f1_score(y_true, y_pred):.2f}")

# ── Error Breakdown ───────────────────────────────────
print("\nError Breakdown")
print("========")
print(f"Total wrong predictions = {FP + FN}")
print(f"False Positives (true=negative, predicted=positive) = {FP}")
print(f"False Negatives (true=positive, predicted=negative) = {FN}")

# ── Confidence of wrong predictions ───────────────────
wrong = df[df["sentiment"] != df["predicted"]]
print(f"\nAverage confidence on wrong predictions = {wrong['confidence'].mean():.3f}")
print(f"High confidence wrong (>0.9)            = {len(wrong[wrong['confidence'] > 0.9])}")
print(f"Low confidence wrong  (<0.6)            = {len(wrong[wrong['confidence'] < 0.6])}")