# ============================================================
# src/app.py — Heart Disease Prediction API
# FastAPI + Pickle model + Prometheus Monitoring
# ============================================================


import pickle
import time
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram,
    generate_latest, CONTENT_TYPE_LATEST
)


# ============================================================
# LOAD MODEL FROM PICKLE FILE (not MLflow registry)
# ============================================================


try:
    with open("models/heart_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded from models/heart_model.pkl")
except FileNotFoundError:
    print("❌ heart_model.pkl not found! Run save_model.py first.")
    raise


# ============================================================
# PROMETHEUS METRICS
# ============================================================


PREDICTION_COUNTER = Counter(
    "heart_predictions_total",
    "Total predictions made",
    ["result"]
)


PREDICTION_LATENCY = Histogram(
    "heart_prediction_latency_seconds",
    "Prediction response time in seconds"
)


REQUEST_COUNTER = Counter(
    "heart_requests_total",
    "Total HTTP requests",
    ["endpoint", "status"]
)


# ============================================================
# FASTAPI APP
# ============================================================


app = FastAPI(
    title       = "Heart Disease Prediction API",
    description = "MLOps Pipeline — Random Forest Classifier",
    version     = "1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"]
)


# ============================================================
# INPUT SCHEMA
# ============================================================


class PatientData(BaseModel):
    age:      float
    sex:      float
    cp:       float
    trestbps: float
    chol:     float
    fbs:      float
    restecg:  float
    thalach:  float
    exang:    float
    oldpeak:  float
    slope:    float
    ca:       float
    thal:     float


    model_config = {
        "json_schema_extra": {
            "examples": [{
                "age": 52, "sex": 1, "cp": 0,
                "trestbps": 125, "chol": 212,
                "fbs": 0, "restecg": 1,
                "thalach": 168, "exang": 0,
                "oldpeak": 1.0, "slope": 2,
                "ca": 2, "thal": 3
            }]
        }
    }


# ============================================================
# ENDPOINTS
# ============================================================


@app.get("/")
def root():
    REQUEST_COUNTER.labels(endpoint="/", status="200").inc()
    return {
        "message" : "Heart Disease Prediction API",
        "status"  : "running",
        "version" : "1.0.0",
        "docs"    : "/docs",
        "metrics" : "/metrics"
    }



@app.get("/health")
def health():
    REQUEST_COUNTER.labels(endpoint="/health", status="200").inc()
    return {
        "status" : "healthy",
        "model"  : "Random Forest"
    }



@app.post("/predict")
def predict(patient: PatientData):
    start = time.time()
    try:
        features = np.array([[
            patient.age, patient.sex, patient.cp,
            patient.trestbps, patient.chol, patient.fbs,
            patient.restecg, patient.thalach, patient.exang,
            patient.oldpeak, patient.slope, patient.ca, patient.thal
        ]])


        prediction  = int(model.predict(features)[0])
        probability = model.predict_proba(features)[0]
        latency     = round(time.time() - start, 4)
        label       = "disease" if prediction == 1 else "no_disease"


        PREDICTION_COUNTER.labels(result=label).inc()
        REQUEST_COUNTER.labels(endpoint="/predict", status="200").inc()
        PREDICTION_LATENCY.observe(latency)


        return {
            "prediction"          : prediction,
            "result"              : label,
            "message"             : "Heart disease detected!"
                                    if prediction == 1
                                    else "No heart disease detected.",
            "probability_disease" : round(float(probability[1]), 4),
            "probability_healthy" : round(float(probability[0]), 4),
            "latency_seconds"     : latency
        }


    except Exception as e:
        REQUEST_COUNTER.labels(endpoint="/predict", status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))



@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)