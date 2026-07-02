import pandas as pd
import re
from transformers import pipeline

# ══════════════════════════════════════════════════════
# Run 2 — DistilBERT + Improvement Layer on test_2.csv
# ══════════════════════════════════════════════════════

# ── Load test set ─────────────────────────────────────
df = pd.read_csv("test_2.csv")
print("Run 2 — test_2.csv WITH improvement layer")
print("========")
print(f"Dataset loaded : {df.shape}")

# ── Load model ────────────────────────────────────────
print("\nLoading model...")
classifier = pipeline(
    "sentiment-analysis",
    model="DeepAxion/distilbert-imdb-sentiment"
)
print("Model loaded")


# ══════════════════════════════════════════════════════
# IMPROVEMENT LAYER — 3 lightweight interventions
# ══════════════════════════════════════════════════════

def preprocess_review(review):
    """
    Applies 3 rule-based improvements before sending to model.
    Returns modified review text.
    """
    text = str(review).strip()

    # ── Intervention 1: Negation Amplification ────────
    # Join negation with following word into single token
    negation_words = ["not", "never", "no", "nothing", "barely",
                       "hardly", "without", "n't"]

    for neg in negation_words:
        # pattern: negation + space + word → negation_word
        pattern = r'\b(' + neg + r')\s+(\w+)'
        text = re.sub(pattern, r'\1_\2', text, flags=re.IGNORECASE)

    # ── Intervention 2: Contrast Reweighting ──────────
    # If "but" is present, duplicate the second half
    # so its signal is amplified for the model
    if " but " in text.lower():
        parts = re.split(r'\s+but\s+', text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            # emphasize the second part by repeating key phrase
            text = parts[0] + " but " + parts[1] + " " + parts[1]

    return text[:512]


def predict_with_confidence_check(review):
    """
    Runs prediction with confidence-based fallback.
    Returns (label, confidence, was_flagged).
    """
    original     = str(review)
    processed    = preprocess_review(review)

    result       = classifier(processed)[0]
    label        = result["label"].lower()
    confidence   = result["score"]

    # ── Intervention 3: Confidence Threshold Override ─
    # If confidence low AND review very short → keep prediction
    # but flag it for reporting
    word_count   = len(original.split())
    was_flagged  = confidence < 0.6 and word_count < 5

    return label, confidence, was_flagged


# ══════════════════════════════════════════════════════
# Run predictions
# ══════════════════════════════════════════════════════

print("\nRunning predictions with improvement layer...")

y_true       = []
y_pred       = []
y_score      = []
flagged_list = []

for i, row in df.iterrows():
    review     = row["review"]
    true_label = row["sentiment"]

    pred_label, confidence, was_flagged = predict_with_confidence_check(review)

    y_true.append(true_label)
    y_pred.append(pred_label)
    y_score.append(confidence)
    flagged_list.append(was_flagged)

    if (i + 1) % 1000 == 0:
        print(f"  Processed {i + 1} / 15000")

print("\nAll predictions done")

# ── Save predictions ──────────────────────────────────
df["predicted"]  = y_pred
df["confidence"] = y_score
df["flagged"]    = flagged_list
df.to_csv("rt_predictions_test2_improved.csv", index=False)


# ══════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════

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
print("RESULTS — Run 2 with Improvement Layer")
print("=" * 50)
print(f"TP = {TP}")
print(f"TN = {TN}")
print(f"FP = {FP}")
print(f"FN = {FN}")
print(f"\nAccuracy  = {ev.accuracy(y_true, y_pred):.4f}")
print(f"Precision = {ev.precision(y_true, y_pred):.4f}")
print(f"Recall    = {ev.recall(y_true, y_pred):.4f}")
print(f"F1 Score  = {ev.f1_score(y_true, y_pred):.4f}")

# ── Comparison with baseline ──────────────────────────
print("\n" + "=" * 50)
print("COMPARISON — Baseline (test_1) vs Improved (test_2)")
print("=" * 50)
print(f"                Baseline    Improved")
print(f"Accuracy        0.8200      {ev.accuracy(y_true, y_pred):.4f}")
print(f"Precision       0.8000      {ev.precision(y_true, y_pred):.4f}")
print(f"Recall          0.8400      {ev.recall(y_true, y_pred):.4f}")
print(f"F1 Score        0.8200      {ev.f1_score(y_true, y_pred):.4f}")

# ── Error breakdown ───────────────────────────────────
wrong = df[df["sentiment"] != df["predicted"]].copy()
print(f"\nTotal wrong                    = {len(wrong)}")
print(f"High confidence wrong (>0.9)   = {len(wrong[wrong['confidence'] > 0.9])}")
print(f"Low confidence wrong  (<0.6)   = {len(wrong[wrong['confidence'] < 0.6])}")
print(f"Flagged (short + uncertain)    = {sum(flagged_list)}")

# ── Save wrong predictions ────────────────────────────
wrong.to_csv("rt_wrong_predictions_test2_improved.csv", index=False)
print(f"\nWrong predictions saved as rt_wrong_predictions_test2_improved.csv")