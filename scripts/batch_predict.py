import pandas as pd
import argparse
from transformers import pipeline

parser = argparse.ArgumentParser()

parser.add_argument("--input-file", required=True)
parser.add_argument("--output-file", required=True)

args = parser.parse_args()

classifier = pipeline(
    "sentiment-analysis",
    model="model_output",
    tokenizer="model_output"
)

df = pd.read_csv(args.input_file)

sentiments = []
confidences = []

for text in df["text"]:

    result = classifier(str(text))[0]

    sentiment = (
        "positive"
        if result["label"] == "LABEL_1"
        else "negative"
    )

    sentiments.append(sentiment)
    confidences.append(result["score"])

df["predicted_sentiment"] = sentiments
df["confidence"] = confidences

df.to_csv(args.output_file, index=False)

print("Predictions saved to:")
print(args.output_file)