import pandas as pd

# ── Load the full file ─────────────────────────────────
df = pd.read_csv("rotten_tomatoes_movie_reviews.csv")

print(f"Full dataset size: {df.shape}")

# ── Keep only the two columns we need ─────────────────
df = df[["reviewText", "scoreSentiment"]]

# ── Remove rows where reviewText or scoreSentiment is empty ──
df = df.dropna(subset=["reviewText", "scoreSentiment"])

# ── Keep only POSITIVE and NEGATIVE rows ──────────────
# (some rows may have other values — remove them)
df = df[df["scoreSentiment"].isin(["POSITIVE", "NEGATIVE"])]

print(f"After cleaning: {df.shape}")
print(f"POSITIVE reviews: {len(df[df['scoreSentiment'] == 'POSITIVE'])}")
print(f"NEGATIVE reviews: {len(df[df['scoreSentiment'] == 'NEGATIVE'])}")

# ── Take 5000 positive and 5000 negative = 10k balanced ──
df_positive = df[df["scoreSentiment"] == "POSITIVE"].sample(7500, random_state=42)
df_negative = df[df["scoreSentiment"] == "NEGATIVE"].sample(7500, random_state=42)

df_balanced = pd.concat([df_positive, df_negative])

# ── Shuffle the final dataset ─────────────────────────
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# ── Rename columns to match your IMDb format exactly ──
df_balanced = df_balanced.rename(columns={
    "reviewText":     "review",
    "scoreSentiment": "sentiment"
})

# ── Convert POSITIVE/NEGATIVE to match IMDb format ────
df_balanced["sentiment"] = df_balanced["sentiment"].str.lower()

# ── Preview the result ────────────────────────────────
print(f"\nFinal dataset size: {df_balanced.shape}")
print(f"positive: {len(df_balanced[df_balanced['sentiment'] == 'positive'])}")
print(f"negative: {len(df_balanced[df_balanced['sentiment'] == 'negative'])}")
print("\nSample rows:")
print(df_balanced.head(3))

# ── Save to CSV ───────────────────────────────────────
df_balanced.to_csv("rotten_tomatoes_cleaned.csv", index=False)
print("\nSaved as rotten_tomatoes_cleaned.csv")




df = pd.read_csv("rotten_tomatoes_cleaned.csv")

# check shape and labels
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Sentiment values: {df['sentiment'].unique()}")
print(f"Any missing values: {df.isnull().sum().tolist()}")

# check average review length
df["word_count"] = df["review"].str.split().str.len()
print(f"\nAverage words per review : {df['word_count'].mean():.0f}")
print(f"Shortest review          : {df['word_count'].min()} words")
print(f"Longest review           : {df['word_count'].max()} words")

# print 3 full reviews so you can see what they look like
print("\n--- Sample Positive Review ---")
print(df[df["sentiment"] == "positive"]["review"].iloc[0])

print("\n--- Sample Negative Review ---")
print(df[df["sentiment"] == "negative"]["review"].iloc[0])