
import pandas as pd
from transformers import AutoTokenizer

# load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "DeepAxion/distilbert-imdb-sentiment"
)

df = pd.read_csv("test_1.csv")

# count token lengths for every review
token_lengths = []
for review in df["review"]:
    tokens = tokenizer(str(review), truncation=False)["input_ids"]
    token_lengths.append(len(tokens))

print(f"Average token length : {sum(token_lengths)/len(token_lengths):.1f}")
print(f"Max token length     : {max(token_lengths)}")
print(f"Reviews over 512 tok : {sum(1 for t in token_lengths if t > 512)}")
print(f"Reviews over 256 tok : {sum(1 for t in token_lengths if t > 256)}")
print(f"Reviews under 50 tok : {sum(1 for t in token_lengths if t < 50)}")