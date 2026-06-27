import pandas as pd
from transformers import pipeline

# ── Load cleaned RT dataset ───────────────────────────
df = pd.read_csv("rotten_tomatoes_cleaned.csv")
print(f"Dataset loaded : {df.shape}")
print(f"positive       : {len(df[df['sentiment'] == 'positive'])}")
print(f"negative       : {len(df[df['sentiment'] == 'negative'])}")

# ── Load model ────────────────────────────────────────
print("\nLoading model...")
classifier = pipeline(
    "sentiment-analysis",
    model="DeepAxion/distilbert-imdb-sentiment"
)
print("Model loaded successfully")

# ── Run predictions ───────────────────────────────────
print("\nRunning predictions on 15,000 reviews...")
print("This may take 10 to 20 minutes on CPU...")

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
        print(f"  Processed {i + 1} / 15000 reviews")

print("\nAll predictions done")

# ── Save results ──────────────────────────────────────
df["predicted"]  = y_pred
df["confidence"] = y_score
df.to_csv("rt_predictions.csv", index=False)
print("Saved as rt_predictions.csv")

# ── Quick accuracy check ──────────────────────────────
correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
print(f"\nQuick accuracy : {correct / len(y_true):.2f}")
print(f"Correct        : {correct} / {len(y_true)}")

# ── Sample preview ────────────────────────────────────
print("\nSample predictions:")
print(df[["review", "sentiment", "predicted", "confidence"]].head(5).to_string())
