# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import json
from datetime import datetime

# ----------------------------
# Pydantic model for input
# ----------------------------
class InputData(BaseModel):
    data: list  # list of feature lists, e.g., [[5.1, 3.5, 1.4, 0.2]]

# ----------------------------
# Load trained model
# ----------------------------
MODEL_PATH = os.path.join("model.pkl")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="MLOps Capstone API")

# ----------------------------
# Health check endpoint
# ----------------------------
@app.get("/health")
def health():
    return {"status": "ok"}

# ----------------------------
# Predict endpoint
# ----------------------------
@app.post("/predict")
def predict(input_data: InputData):
    # Convert input to DataFrame
    df = pd.DataFrame(input_data.data)
    
    # Make prediction
    try:
        preds = model.predict(df)
        error_flag = False
    except Exception as e:
        preds = []
        error_flag = True
    
    # Logging for monitoring
    os.makedirs("logs", exist_ok=True)
    log_entry = {
        "time": datetime.utcnow().isoformat(),
        "inputs_shape": df.shape,
        "num_preds": len(preds),
        "error": error_flag
    }
    with open("logs/predictions.log", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    
    if error_flag:
        return {"error": "Prediction failed. Check input format."}
    
    return {"predictions": preds.tolist()}

# ----------------------------
# Optional root endpoint
# ----------------------------
@app.get("/")
def root():
    return {"message": "FastAPI MLOps Capstone is running!"}
