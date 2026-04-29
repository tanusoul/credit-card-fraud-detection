from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import sys
sys.path.append(".")
from src.predict import predict_transaction

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="ML-powered API to detect fraudulent credit card transactions",
    version="1.0.0"
)

class Transaction(BaseModel):
    V1: float;  V2: float;  V3: float;  V4: float;  V5: float
    V6: float;  V7: float;  V8: float;  V9: float;  V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    Amount: float
    Time: float
    threshold: float = 0.5

class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: int
    label: str
    alert: bool

@app.get("/")
def root():
    return {"message": "Fraud Detection API is live", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    try:
        txn_dict  = txn.dict()
        threshold = txn_dict.pop("threshold")
        result    = predict_transaction(txn_dict, threshold=threshold)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
def predict_batch(transactions: list[Transaction]):
    results = []
    for txn in transactions:
        txn_dict  = txn.dict()
        threshold = txn_dict.pop("threshold")
        results.append(predict_transaction(txn_dict, threshold=threshold))
    return {"count": len(results), "predictions": results}