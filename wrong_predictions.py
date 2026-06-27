import pandas as pd

df = pd.read_csv("rt_predictions.csv")

# get all wrong predictions
wrong = df[df["sentiment"] != df["predicted"]].copy()
wrong = wrong.reset_index(drop=True)

print(f"Total wrong predictions = {len(wrong)}")
print(f"High confidence wrong   = {len(wrong[wrong['confidence'] > 0.9])}")

# ── Extract two groups ────────────────────────────────

# Group 1 — high confidence wrong (most interesting)
high_conf_wrong = wrong[wrong["confidence"] > 0.9].copy()
high_conf_wrong = high_conf_wrong.sort_values("confidence", ascending=False)

# Group 2 — false positives (negative review called positive)
false_positives = wrong[wrong["predicted"] == "positive"].copy()
false_positives = false_positives.sort_values("confidence", ascending=False)

# Group 3 — false negatives (positive review called negative)
false_negatives = wrong[wrong["predicted"] == "negative"].copy()
false_negatives = false_negatives.sort_values("confidence", ascending=False)

# ── Print top 10 from each group ──────────────────────

print("\n" + "="*60)
print("TOP 10 HIGH CONFIDENCE WRONG PREDICTIONS")
print("="*60)
for i, row in high_conf_wrong.head(10).iterrows():
    print(f"\nReview     : {row['review']}")
    print(f"True label : {row['sentiment']}")
    print(f"Predicted  : {row['predicted']}")
    print(f"Confidence : {row['confidence']:.4f}")
    print("-"*60)

print("\n" + "="*60)
print("TOP 10 FALSE POSITIVES (true=negative predicted=positive)")
print("="*60)
for i, row in false_positives.head(10).iterrows():
    print(f"\nReview     : {row['review']}")
    print(f"True label : {row['sentiment']}")
    print(f"Predicted  : {row['predicted']}")
    print(f"Confidence : {row['confidence']:.4f}")
    print("-"*60)

print("\n" + "="*60)
print("TOP 10 FALSE NEGATIVES (true=positive predicted=negative)")
print("="*60)
for i, row in false_negatives.head(10).iterrows():
    print(f"\nReview     : {row['review']}")
    print(f"True label : {row['sentiment']}")
    print(f"Predicted  : {row['predicted']}")
    print(f"Confidence : {row['confidence']:.4f}")
    print("-"*60)

# ── Save all wrong predictions to CSV ─────────────────
wrong.to_csv("rt_wrong_predictions.csv", index=False)
print(f"\nAll wrong predictions saved as rt_wrong_predictions.csv")