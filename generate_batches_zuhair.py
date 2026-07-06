import pandas as pd

# ══════════════════════════════════════════════════════
# Generate Zuhair's 6 unique batch files
# zt_train_1/2/3.csv  → 15,000 each (training)
# zt_test_1/2/3.csv   → 15,000 each (testing)
# Zero overlap with any previously used data
# Seed: 500 (separate from Wasi's seed 100)
# ══════════════════════════════════════════════════════

# ── Step 1: Load raw dataset ──────────────────────────
print("Loading raw dataset...")
df_raw = pd.read_csv("rotten_tomatoes_movie_reviews.csv")
df_raw = df_raw[["reviewText", "scoreSentiment"]]
df_raw = df_raw.dropna(subset=["reviewText", "scoreSentiment"])
df_raw = df_raw[df_raw["scoreSentiment"].isin(["POSITIVE", "NEGATIVE"])]
print(f"Total raw reviews: {len(df_raw)}")

# ── Step 2: Collect ALL previously used reviews ───────
print("\nCollecting previously used reviews to exclude...")
used_reviews = set()

previously_used_files = [
    ("rotten_tomatoes_cleaned.csv", "review"),
    ("train_1.csv",                 "review"),
    ("train_2.csv",                 "review"),
    ("train_3.csv",                 "review"),
    ("test_1.csv",                  "review"),
    ("test_2.csv",                  "review"),
    ("test_3.csv",                  "review"),
]

for filename, col in previously_used_files:
    try:
        df_file = pd.read_csv(filename)
        for review in df_file[col]:
            used_reviews.add(str(review).strip())
        print(f"  Excluded {len(df_file):6,} reviews from {filename}")
    except FileNotFoundError:
        print(f"  WARNING: {filename} not found — skipping")

print(f"\nTotal reviews to exclude: {len(used_reviews):,}")

# ── Step 3: Remove used reviews from pool ─────────────
df_pool = df_raw[
    ~df_raw["reviewText"].str.strip().isin(used_reviews)
].copy()
print(f"Reviews remaining after exclusion: {len(df_pool):,}")

# ── Step 4: Remove internal duplicates ───────────────
before = len(df_pool)
df_pool = df_pool.drop_duplicates(subset=["reviewText"])
print(f"Removed {before - len(df_pool):,} internal duplicates")
print(f"Final clean pool: {len(df_pool):,}")

# ── Step 5: Split by sentiment ────────────────────────
pool_pos = df_pool[df_pool["scoreSentiment"] == "POSITIVE"]
pool_neg = df_pool[df_pool["scoreSentiment"] == "NEGATIVE"]
print(f"\nPool POSITIVE: {len(pool_pos):,}")
print(f"Pool NEGATIVE: {len(pool_neg):,}")

# capacity check
REVIEWS_PER_FILE = 15000
PER_CLASS        = REVIEWS_PER_FILE // 2    # 7,500
NUM_FILES        = 6
TOTAL_PER_CLASS  = PER_CLASS * NUM_FILES    # 45,000

if len(pool_neg) < TOTAL_PER_CLASS:
    print(f"\nERROR: Not enough NEGATIVE reviews")
    print(f"  Needed : {TOTAL_PER_CLASS:,}")
    print(f"  Available: {len(pool_neg):,}")
else:
    print(f"\nCapacity check PASSED")
    print(f"  Needed per class : {TOTAL_PER_CLASS:,}")
    print(f"  Available NEGATIVE: {len(pool_neg):,}")

# ── Step 6: Shuffle with Zuhair's seed (500) ──────────
# Different from Wasi's seed (100) to guarantee separation
pool_pos = pool_pos.sample(frac=1, random_state=500).reset_index(drop=True)
pool_neg = pool_neg.sample(frac=1, random_state=500).reset_index(drop=True)

# ── Step 7: Generate 6 non-overlapping files ──────────
filenames = [
    "zt_train_1.csv",
    "zt_train_2.csv",
    "zt_train_3.csv",
    "zt_test_1.csv",
    "zt_test_2.csv",
    "zt_test_3.csv",
]

print(f"\nGenerating 6 files ({REVIEWS_PER_FILE:,} reviews each)...")
print("=" * 55)

for i, filename in enumerate(filenames):
    start = i * PER_CLASS
    end   = start + PER_CLASS

    batch_pos = pool_pos.iloc[start:end]
    batch_neg = pool_neg.iloc[start:end]

    batch = pd.concat([batch_pos, batch_neg])
    batch = batch.sample(frac=1, random_state=700 + i).reset_index(drop=True)

    batch = batch.rename(columns={
        "reviewText":     "review",
        "scoreSentiment": "sentiment"
    })
    batch["sentiment"] = batch["sentiment"].str.lower()

    batch.to_csv(filename, index=False)

    pos_count = len(batch[batch["sentiment"] == "positive"])
    neg_count = len(batch[batch["sentiment"] == "negative"])
    print(f"  {filename:20s} | size: {len(batch):,} | pos: {pos_count:,} | neg: {neg_count:,}")

# ── Step 8: Full Verification Report ─────────────────
print(f"\n{'='*55}")
print("VERIFICATION REPORT")
print(f"{'='*55}")

all_new_reviews = {}
duplicate_found = False

for filename in filenames:
    df_file = pd.read_csv(filename)
    for review in df_file["review"]:
        review_str = str(review).strip()
        if review_str in all_new_reviews:
            duplicate_found = True
            print(f"  DUPLICATE: '{review_str[:60]}...'")
        else:
            all_new_reviews[review_str] = filename

# check overlap with all previously used files
overlap_count = sum(
    1 for r in all_new_reviews if r in used_reviews
)

print(f"Total unique reviews across 6 new files : {len(all_new_reviews):,}")
print(f"Expected total                          : {NUM_FILES * REVIEWS_PER_FILE:,}")
print(f"Duplicates within new files             : {'NONE ✅' if not duplicate_found else 'FOUND ❌'}")
print(f"Overlap with all previously used data   : {overlap_count} {'✅' if overlap_count == 0 else '❌'}")

if not duplicate_found and overlap_count == 0:
    print(f"\nAll 6 files generated successfully — zero overlap confirmed")
else:
    print(f"\nWARNING: Issues found — do not use these files")