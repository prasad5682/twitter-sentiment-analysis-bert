# Twitter Sentiment Analysis using DistilBERT, FastAPI, Streamlit, and Docker

## Project Overview

This project implements an end-to-end Sentiment Analysis system using a fine-tuned DistilBERT model. The application classifies text sentiment as Positive or Negative and provides a confidence score for each prediction.

The project includes:

* Data preprocessing pipeline
* Model training and evaluation
* Batch prediction utility
* FastAPI REST API
* Streamlit web interface
* Docker containerization
* Docker Compose deployment

---

## Project Structure

```text
twitter-sentiment-analysis
│
├── data
│   ├── raw
│   └── processed
│       ├── train.csv
│       └── test.csv
│
├── model_output
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── vocab.txt
│
├── results
│   ├── metrics.json
│   ├── run_summary.json
│   └── predictions.csv
│
├── scripts
│   ├── preprocess.py
│   ├── train.py
│   └── batch_predict.py
│
├── src
│   ├── api.py
│   └── ui.py
│
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

---

## Features

* DistilBERT-based sentiment classification
* REST API using FastAPI
* Interactive UI using Streamlit
* Batch prediction support
* Dockerized deployment
* Health monitoring endpoint

---

## Technologies Used

* Python 3.11
* Transformers (Hugging Face)
* DistilBERT
* PyTorch
* FastAPI
* Streamlit
* Pandas
* Scikit-learn
* Docker
* Docker Compose

---

## Installation

### Clone Repository

```bash
git clone <repository-url>
cd twitter-sentiment-analysis
```

### Create Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Data Preprocessing

Generate processed datasets:

```bash
py scripts\preprocess.py
```

Output:

```text
data/processed/train.csv
data/processed/test.csv
```

---

## Model Training

Train DistilBERT model:

```bash
py scripts\train.py
```

Outputs:

```text
model_output/
results/metrics.json
results/run_summary.json
```

---

## Model Evaluation

Evaluation metrics are stored in:

```text
results/metrics.json
```

Example:

```json
{
  "accuracy": 0.511,
  "precision": 0.0,
  "recall": 0.0,
  "f1_score": 0.0
}
```

---

## Running FastAPI

Start API server:

```bash
py -m uvicorn src.api:app --reload
```

API URL:

```text
http://localhost:8000
```

Health Check:

```text
GET /health
```

Response:

```json
{
  "status": "ok"
}
```

Prediction Endpoint:

```text
POST /predict
```

Request:

```json
{
  "text": "I love this movie"
}
```

Response:

```json
{
  "sentiment": "positive",
  "confidence": 0.92
}
```

---

## Running Streamlit UI

Start UI:

```bash
py -m streamlit run src/ui.py
```

Open:

```text
http://localhost:8501
```

Features:

* Enter custom text
* Predict sentiment
* Display confidence score

---

## Batch Prediction

Create input CSV:

```csv
text
I love this movie
This product is terrible
ChatGPT is amazing
```

Run:

```bash
py scripts\batch_predict.py --input-file data\unseen\predict_data.csv --output-file results\predictions.csv
```

Output:

```csv
text,predicted_sentiment,confidence
```

---

## Docker Deployment

### Build Containers

```bash
docker compose build --no-cache
```

### Start Services

```bash
docker compose up
```

### Stop Services

```bash
docker compose down
```

---

## Docker Services

### API

```text
http://localhost:8000
```

### Streamlit UI

```text
http://localhost:8501
```

---

## Environment Variables

Example `.env.example`

```env
API_PORT=8000
UI_PORT=8501
MODEL_PATH=model_output
MODEL_NAME=distilbert-base-uncased
```

---

## Future Improvements

* Train on larger dataset
* Increase epochs
* Improve model accuracy
* Add authentication
* Deploy to cloud platforms
* Add sentiment visualization dashboard

---

## Author

Prasad

B.Tech Computer Science Engineering

Sentiment Analysis Project using DistilBERT, FastAPI, Streamlit, and Docker.
