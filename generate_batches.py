import pandas as pd

# ── STEP 1: Load original raw file ────────────────────
print("Loading raw dataset...")
df_raw = pd.read_csv("rotten_tomatoes_movie_reviews.csv")

# keep only what we need
df_raw = df_raw[["reviewText", "scoreSentiment"]]
df_raw = df_raw.dropna(subset=["reviewText", "scoreSentiment"])
df_raw = df_raw[df_raw["scoreSentiment"].isin(["POSITIVE", "NEGATIVE"])]

print(f"Total available raw reviews: {len(df_raw)}")


# ── STEP 2: Load the previously used 15k to exclude ──
print("\nLoading previously used file to exclude...")
df_used = pd.read_csv("rotten_tomatoes_cleaned.csv")
print(f"Previously used reviews: {len(df_used)}")


# ── STEP 3: Remove already-used reviews from raw pool ─
# we match on the review text content
used_reviews_set = set(df_used["review"].tolist())

df_pool = df_raw[~df_raw["reviewText"].isin(used_reviews_set)].copy()
print(f"Reviews remaining in pool after exclusion: {len(df_pool)}")


# ── STEP 4: Drop any internal duplicates in the pool ─
before_dedupe = len(df_pool)
df_pool = df_pool.drop_duplicates(subset=["reviewText"])
after_dedupe = len(df_pool)
print(f"Removed {before_dedupe - after_dedupe} internal duplicates")
print(f"Final clean pool size: {len(df_pool)}")


# ── STEP 5: Split pool by sentiment ──────────────────
pool_pos = df_pool[df_pool["scoreSentiment"] == "POSITIVE"]
pool_neg = df_pool[df_pool["scoreSentiment"] == "NEGATIVE"]

print(f"\nPool POSITIVE: {len(pool_pos)}")
print(f"Pool NEGATIVE: {len(pool_neg)}")


# ── STEP 6: Shuffle both pools once with fixed seed ──
# this guarantees no overlap when we slice next
pool_pos = pool_pos.sample(frac=1, random_state=100).reset_index(drop=True)
pool_neg = pool_neg.sample(frac=1, random_state=100).reset_index(drop=True)


# ── STEP 7: Slice 6 non-overlapping batches ──────────
# each batch needs 7,500 positive + 7,500 negative
# total needed = 6 × 7,500 = 45,000 of each sentiment

REVIEWS_PER_FILE  = 15000
PER_CLASS         = REVIEWS_PER_FILE // 2   # 7,500

filenames = [
    "train_1.csv", "train_2.csv", "train_3.csv",
    "test_1.csv",  "test_2.csv",  "test_3.csv",
]

print("\nGenerating 6 unique batches...")
print("=" * 50)

for i, filename in enumerate(filenames):

    # take next slice from pool — no overlap because we slice sequentially
    start = i * PER_CLASS
    end   = start + PER_CLASS

    batch_pos = pool_pos.iloc[start:end]
    batch_neg = pool_neg.iloc[start:end]

    # combine, shuffle within the batch, reset index
    batch = pd.concat([batch_pos, batch_neg])
    batch = batch.sample(frac=1, random_state=200 + i).reset_index(drop=True)

    # rename columns to match IMDb format
    batch = batch.rename(columns={
        "reviewText":     "review",
        "scoreSentiment": "sentiment"
    })
    batch["sentiment"] = batch["sentiment"].str.lower()

    # save
    batch.to_csv(filename, index=False)

    pos_count = len(batch[batch["sentiment"] == "positive"])
    neg_count = len(batch[batch["sentiment"] == "negative"])
    print(f"  {filename:15s} | size: {len(batch)} | pos: {pos_count} | neg: {neg_count}")


# ── STEP 8: Verification Report ──────────────────────
print("\n" + "=" * 50)
print("VERIFICATION REPORT")
print("=" * 50)

all_reviews_across_files = {}
duplicate_found          = False

for filename in filenames:
    df_file = pd.read_csv(filename)
    for review in df_file["review"]:
        if review in all_reviews_across_files:
            duplicate_found = True
            print(f"  ❌ DUPLICATE FOUND: '{review[:50]}...'")
            print(f"     appears in {all_reviews_across_files[review]} and {filename}")
        else:
            all_reviews_across_files[review] = filename

# check overlap with the previously used file
overlap_count = 0
for review in df_used["review"]:
    if review in all_reviews_across_files:
        overlap_count += 1

print(f"\nTotal unique reviews across all 6 files : {len(all_reviews_across_files)}")
print(f"Expected total                          : {6 * REVIEWS_PER_FILE}")
print(f"Duplicates within new files             : {'NONE ✅' if not duplicate_found else 'FOUND ❌'}")
print(f"Overlap with previously used 15k file   : {overlap_count} ({'NONE ✅' if overlap_count == 0 else 'FOUND ❌'})")

print("\nAll 6 batch files generated successfully")