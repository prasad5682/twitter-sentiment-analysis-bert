from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Twitter Sentiment Analysis API")

classifier = pipeline(
    "sentiment-analysis",
    model="model_output",
    tokenizer="model_output"
)

class PredictionRequest(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

# @app.post("/predict")
# def predict(request: PredictionRequest):

#     if not request.text.strip():
#         raise HTTPException(
#             status_code=400,
#             detail="Text cannot be empty"
#         )

#     result = classifier(request.text)[0]

#     return {
#         "sentiment": result["label"],
#         "confidence": float(result["score"])
#     }
@app.post("/predict")
def predict(request: PredictionRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    result = classifier(request.text)[0]

    sentiment = (
        "positive"
        if result["label"] == "LABEL_1"
        else "negative"
    )

    return {
        "sentiment": sentiment,
        "confidence": float(result["score"])
    }