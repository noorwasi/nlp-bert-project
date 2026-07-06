import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── mount Drive ───────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

# ── set device ────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── load Zuhair's saved fine-tuned model ──────────────
# change this path to wherever Zuhair saved the model
FT_MODEL_PATH = '/content/drive/MyDrive/nlp-project/finetuned_model_run1'

tokenizer_ft = AutoTokenizer.from_pretrained(FT_MODEL_PATH)
model_ft     = AutoModelForSequenceClassification.from_pretrained(FT_MODEL_PATH)
model_ft     = model_ft.to(device)

print("model_ft loaded successfully")
print(f"Model on: {device}")