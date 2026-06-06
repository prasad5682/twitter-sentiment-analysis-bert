from datasets import load_dataset
import pandas as pd
import os
import re

def clean_text(text):
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\\s]", "", text)
    return text.strip()

os.makedirs("data/processed", exist_ok=True)

print("Loading IMDB dataset...")

dataset = load_dataset("imdb")

train_df = pd.DataFrame(dataset["train"])
test_df = pd.DataFrame(dataset["test"])

train_df["text"] = train_df["text"].apply(clean_text)
test_df["text"] = test_df["text"].apply(clean_text)

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("Done!")
print("Files created:")
print("data/processed/train.csv")
print("data/processed/test.csv")