
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, DistilBertForSequenceClassification, DistilBertTokenizer
import time
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="Production REST API for DistilBERT sentiment classification",
    version="1.0.0"
)

# Load model on startup
print("Loading model...")
model     = DistilBertForSequenceClassification.from_pretrained("./model")
tokenizer = DistilBertTokenizer.from_pretrained("./model")
sentiment = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=-1
)
print("Model loaded successfully")

# Request and response schemas
class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    model: str
    version: str

# Routes
@app.get("/", response_model=HealthResponse)
def root():
    return {
        "status": "running",
        "model": "distilbert-base-uncased-finetuned-imdb",
        "version": "1.0.0"
    }

@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "healthy",
        "model": "distilbert-base-uncased-finetuned-imdb",
        "version": "1.0.0"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    start_time = time.time()

    result     = sentiment(request.text)[0]
    label      = "Positive" if result["label"] == "LABEL_1" else "Negative"
    confidence = round(result["score"] * 100, 2)
    latency_ms = round((time.time() - start_time) * 1000, 2)

    logger.info(f"Prediction: {label} ({confidence}%) | Latency: {latency_ms}ms")

    return {
        "text": request.text,
        "sentiment": label,
        "confidence": confidence,
        "latency_ms": latency_ms
    }

@app.post("/predict/batch")
def predict_batch(requests: list[PredictionRequest]):
    start_time = time.time()

    texts   = [r.text for r in requests]
    results = sentiment(texts)

    predictions = []
    for text, result in zip(texts, results):
        predictions.append({
            "text": text,
            "sentiment": "Positive" if result["label"] == "LABEL_1" else "Negative",
            "confidence": round(result["score"] * 100, 2)
        })

    latency_ms = round((time.time() - start_time) * 1000, 2)
    logger.info(f"Batch prediction: {len(texts)} texts | Latency: {latency_ms}ms")

    return {
        "predictions": predictions,
        "total": len(predictions),
        "latency_ms": latency_ms
    }
