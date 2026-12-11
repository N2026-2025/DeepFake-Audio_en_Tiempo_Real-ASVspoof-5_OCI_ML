#!/usr/bin/env python3
"""FastAPI inference app for the ASVspoof 5 Track 1 spoof detector."""

import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Resolve project root for models/
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(BASE, "asvspoof5", "scripts"))

from train_model import FEATURE_COLS  # noqa: E402

MODEL_DIR = os.path.join(BASE, "asvspoof5", "models")

app = FastAPI(title="ASVspoof 5 Spoof Detector", version="2.0.0")


class AudioFeatures(BaseModel):
    """Features acusticas para una sola inferencia."""

    rms_energy: float | None = None
    spectral_centroid: float | None = None
    spectral_rolloff: float | None = None
    spectral_bandwidth: float | None = None
    zcr: float | None = None
    mfcc_1: float | None = None
    mfcc_2: float | None = None
    mfcc_3: float | None = None
    mfcc_4: float | None = None
    mfcc_delta_1: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None


@app.on_event("startup")
def load_models():
    models = {}
    for f in sorted(glob.glob(os.path.join(MODEL_DIR, "spoof_detector_fold*.pkl"))):
        fold = int(os.path.basename(f).replace("spoof_detector_fold", "").replace(".pkl", ""))
        models[fold] = joblib.load(f)
    if not models:
        raise RuntimeError(f"No trained models found in {MODEL_DIR}. Run train_model.py first.")
    metrics_path = os.path.join(MODEL_DIR, "training_metrics.pkl")
    metrics = joblib.load(metrics_path) if os.path.exists(metrics_path) else {}
    app.state.models = models
    app.state.metrics = metrics
    print(f"Loaded {len(models)} LightGBM fold models")


@app.get("/", tags=["root"])
def root():
    return {"message": "ASVspoof 5 Spoof Detector API", "version": "2.0.0"}


@app.post("/predict", tags=["ml"])
def predict(features: AudioFeatures):
    """Predecir si un audio es bonafide o spoof (probabilidad de spoof)."""
    models = getattr(app.state, "models", {})
    if not models:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Construir DataFrame con las columnas que espera el modelo
    row = {}
    for c in FEATURE_COLS:
        val = getattr(features, c, None)
        if val is None:
            raise HTTPException(status_code=400, detail=f"Missing feature: {c}")
        row[c] = val
    X = pd.DataFrame([row])

    probs = []
    for fold, clf in models.items():
        prob = float(clf.predict(X)[0])
        probs.append(prob)

    avg_prob = float(np.mean(probs))
    is_spoof = avg_prob > 0.5

    # Threshold recorded during training
    thr = float(app.state.metrics.get("oof_threshold", 0.5)) if hasattr(app.state, "metrics") else 0.5

    return {
        "spoof_probability": avg_prob,
        "is_spoof": bool(is_spoof),
        "model_version": f"lightgbm_ensamble_{len(probs)}fold",
        "threshold_used": thr,
        "details": {
            f"fold_{k}": float(v) for k, v in zip(sorted(models.keys()), probs),
            "average_probability": avg_prob,
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
