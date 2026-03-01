from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime

app = FastAPI(title="Fraud Detection API")

# Load artifacts
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Ensure logs folder exists
os.makedirs("logs", exist_ok=True)

# Define input schema
class Transaction(BaseModel):
    features: list  # expects full feature list (30 values)

@app.post("/predict")
def predict(transaction: Transaction):
    values = np.array(transaction.features).reshape(1, -1)
    scaled = scaler.transform(values)

    probability = model.predict_proba(scaled)[0][1]

    # Custom threshold
    threshold = 0.3
    prediction = int(probability > threshold)

    # Log prediction
    log_data = {
        "timestamp": datetime.now(),
        "probability": probability,
        "prediction": prediction
    }

    log_df = pd.DataFrame([log_data])
    log_file = "logs/predictions_log.csv"

    if os.path.exists(log_file):
        log_df.to_csv(log_file, mode="a", header=False, index=False)
    else:
        log_df.to_csv(log_file, index=False)

    return {
        "fraud_probability": float(probability),
        "fraud_prediction": prediction
    }