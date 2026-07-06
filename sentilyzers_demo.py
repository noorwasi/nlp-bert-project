"""
=============================================================
Sentilyzers — Movie Review Sentiment Demo
NLProc-Proj-M SS26 | Wasi · Zuhair · Amna · Nefi
=============================================================

HOW TO RUN ON GOOGLE COLAB:
1. Upload this file to Colab or paste into a cell
2. Run Cell 1 to install libraries
3. Run Cell 2 to load the model
4. Run Cell 3 to start the interactive demo

MODELS AVAILABLE:
  - DeepAxion/distilbert-imdb-sentiment  (pre-trained, no fine-tuning)
  - Local fine-tuned model from Google Drive (Zuhair's fine-tuned version)
=============================================================
"""

# ─────────────────────────────────────────────────────────
# CELL 1 — Install required libraries (run once)
# ─────────────────────────────────────────────────────────

# !pip install transformers torch --quiet
# print("Libraries ready")


# ─────────────────────────────────────────────────────────
# CELL 2 — Load the model
# ─────────────────────────────────────────────────────────

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)

# ── Wasi baseline model (pre-trained, no fine-tuning) ────
BASELINE_MODEL = "DeepAxion/distilbert-imdb-sentiment"

# ── Zuhair fine-tuned model path on Google Drive ─────────
# Change this path if saved in a different folder
FINETUNED_MODEL = "/content/drive/MyDrive/nlp-project/finetuned_model_run1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


def load_baseline_model():
    """Loads the pre-trained DistilBERT model (Wasi — no fine-tuning)."""
    print(f"\nLoading baseline model: {BASELINE_MODEL}")
    print("This may take 30 seconds on first run (downloading ~268MB)...")
    clf = pipeline(
        "sentiment-analysis",
        model=BASELINE_MODEL,
        device=0 if torch.cuda.is_available() else -1
    )
    print("Baseline model loaded successfully")
    return clf


def load_finetuned_model():
    """Loads Zuhair's fine-tuned model from Google Drive."""
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL)
        model     = AutoModelForSequenceClassification.from_pretrained(FINETUNED_MODEL)
        model     = model.to(device)
        model.eval()
        print(f"Fine-tuned model loaded from: {FINETUNED_MODEL}")
        return tokenizer, model
    except Exception as e:
        print(f"Could not load fine-tuned model: {e}")
        print("Falling back to baseline model only.")
        return None, None


def predict_baseline(clf, review):
    """Runs inference using the baseline pipeline."""
    result     = clf(review[:512])[0]
    label      = result["label"].upper()
    confidence = result["score"]
    sentiment  = "POSITIVE" if label in ["POSITIVE", "LABEL_1"] else "NEGATIVE"
    return sentiment, confidence


def predict_finetuned(tokenizer, model, review):
    """Runs inference using the fine-tuned model."""
    inputs = tokenizer(
        review,
        return_tensors = "pt",
        truncation     = True,
        max_length     = 128,
        padding        = True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    probs      = torch.softmax(outputs.logits, dim=-1)
    pred_id    = outputs.logits.argmax(dim=-1).item()
    confidence = probs.max().item()
    sentiment  = "POSITIVE" if pred_id == 1 else "NEGATIVE"
    return sentiment, confidence


# ─────────────────────────────────────────────────────────
# CELL 3 — Interactive Demo
# ─────────────────────────────────────────────────────────

def print_banner():
    print("\n" + "=" * 60)
    print("   Sentilyzers — Movie Review Sentiment Analyser")
    print("   NLProc-Proj-M SS26  |  University of Bamberg")
    print("   Fine-tuned DistilBERT  |  Domain: Rotten Tomatoes")
    print("=" * 60)
    print("   Results:  POSITIVE ✅  or  NEGATIVE ❌")
    print("   Confidence: 0.5 (uncertain) → 1.0 (very confident)")
    print("=" * 60)


def print_result(review, b_sent, b_conf, ft_sent=None, ft_conf=None):
    """Prints formatted prediction result."""
    print("\n" + "-" * 60)
    print(f"Review     : {review[:90]}{'...' if len(review) > 90 else ''}")
    print("-" * 60)

    b_icon = "✅" if b_sent == "POSITIVE" else "❌"
    print(f"Baseline   : {b_icon} {b_sent:8s}  |  Confidence: {b_conf:.4f}")

    if ft_sent is not None:
        ft_icon = "✅" if ft_sent == "POSITIVE" else "❌"
        print(f"Fine-Tuned : {ft_icon} {ft_sent:8s}  |  Confidence: {ft_conf:.4f}")

        if b_sent != ft_sent:
            print("⚡ Models disagree — interesting edge case!")

    print("-" * 60)


def run_demo():
    """
    Main demo loop.
    Loads both models and allows interactive review input.
    """
    print_banner()

    # load baseline model
    clf = load_baseline_model()

    # try to load fine-tuned model
    print("\nAttempting to load fine-tuned model from Google Drive...")
    tokenizer, ft_model = load_finetuned_model()
    has_ft = tokenizer is not None and ft_model is not None

    if has_ft:
        print("\n✅ Both models loaded — showing comparison results")
    else:
        print("\n⚠  Only baseline model loaded — showing single model results")

    # ── pre-loaded example reviews for quick demo ─────────
    examples = [
        "This movie was absolutely brilliant from start to finish.",
        "A complete waste of time. Boring and utterly predictable.",
        "With any luck it'll be the last film of this kind.",
        "The film has the appalling, monstrous quality of a nightmare.",
        "Magic and wonder abound, but there remains a frustrating impersonality.",
    ]

    print("\n" + "=" * 60)
    print("QUICK DEMO — Pre-loaded example reviews")
    print("=" * 60)

    for review in examples:
        b_sent, b_conf = predict_baseline(clf, review)
        if has_ft:
            ft_sent, ft_conf = predict_finetuned(tokenizer, ft_model, review)
            print_result(review, b_sent, b_conf, ft_sent, ft_conf)
        else:
            print_result(review, b_sent, b_conf)

    # ── interactive input loop ─────────────────────────────
    print("\n" + "=" * 60)
    print("LIVE INPUT — Type your own review below")
    print("Type 'quit' or 'exit' to stop")
    print("=" * 60)

    while True:
        print()
        review = input("Your review: ").strip()

        if review.lower() in ["quit", "exit", "q"]:
            print("\nThank you for using Sentilyzers! Goodbye.")
            break

        if len(review) == 0:
            print("Please enter a review.")
            continue

        if len(review) < 3:
            print("Review is too short. Please write at least a few words.")
            continue

        b_sent, b_conf = predict_baseline(clf, review)

        if has_ft:
            ft_sent, ft_conf = predict_finetuned(tokenizer, ft_model, review)
            print_result(review, b_sent, b_conf, ft_sent, ft_conf)
        else:
            print_result(review, b_sent, b_conf)


# ─────────────────────────────────────────────────────────
# CELL 4 — Run the demo
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_demo()


# ─────────────────────────────────────────────────────────
# OPTIONAL CELL — Batch evaluation on demo review CSV
# Uncomment and run if you have the demo review CSV file
# ─────────────────────────────────────────────────────────

# def run_batch_demo(csv_path="demo_reviews_set_for_all_3_models.csv"):
#     """
#     Runs both models on a CSV file of demo reviews.
#     Expects columns: review, sentiment (true label).
#     """
#     import pandas as pd
#
#     clf = load_baseline_model()
#     tokenizer, ft_model = load_finetuned_model()
#     has_ft = tokenizer is not None
#
#     df = pd.read_csv(csv_path)
#     print(f"\nRunning batch demo on {len(df)} reviews from {csv_path}\n")
#
#     correct_b  = 0
#     correct_ft = 0
#
#     for i, row in df.iterrows():
#         review   = str(row["review"])
#         true_lbl = str(row["sentiment"]).upper()
#
#         b_sent, b_conf = predict_baseline(clf, review)
#
#         if has_ft:
#             ft_sent, ft_conf = predict_finetuned(tokenizer, ft_model, review)
#             print_result(review, b_sent, b_conf, ft_sent, ft_conf)
#             if ft_sent == true_lbl:
#                 correct_ft += 1
#         else:
#             print_result(review, b_sent, b_conf)
#
#         if b_sent == true_lbl:
#             correct_b += 1
#
#     total = len(df)
#     print(f"\nSUMMARY — {total} reviews")
#     print(f"Baseline   correct: {correct_b}/{total}")
#     if has_ft:
#         print(f"Fine-tuned correct: {correct_ft}/{total}")
#
# run_batch_demo()
