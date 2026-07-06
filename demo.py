from transformers import pipeline

print("=" * 45)
print("  Sentilyzers — Movie Review Sentiment Demo")
print("  Model: DeepAxion DistilBERT (IMDb trained)")
print("  Test domain: Rotten Tomatoes critic language")
print("=" * 45)

classifier = pipeline(
    "sentiment-analysis",
    model="DeepAxion/distilbert-imdb-sentiment"
)

print("\nType a movie review and press Enter.")
print("Type 'quit' to exit.\n")

while True:
    review = input("Your review: ").strip()
    if review.lower() == "quit":
        print("Goodbye!")
        break
    if len(review) == 0:
        print("Please enter a review.\n")
        continue
    result     = classifier(review[:512])[0]
    label      = result["label"]
    confidence = result["score"]
    print(f"  Sentiment  : {label}")
    print(f"  Confidence : {confidence:.4f}")
    print()
    