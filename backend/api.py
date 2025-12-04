#FASTAPI

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="Iris Predict API")

MODEL_PATH = "models/model.pkl"
model = None

class PredictRequest(BaseModel):
    data: list  # list of 4 floats for iris

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = None

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        return {"error": "Model not loaded"}, 500
    arr = np.array(req.data).reshape(1, -1)
    pred = model.predict(arr).tolist()
    return {"prediction": pred}
