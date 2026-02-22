# app.py
from pathlib import Path
from typing import Optional, List, Dict, Any

import joblib
import pandas as pd

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Cardio Risk Predictor")

# Local development: allow all
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

# Load model bundle
bundle = joblib.load(BASE_DIR / "model_bundle.joblib")
model = bundle["model"]
columns_after_dummies = bundle["columns_after_dummies"]

# ---- Typical values for Scheme A (median/mode), computed from training csv ----
def compute_typicals_from_csv(csv_path: Path) -> Dict[str, int]:
    if not csv_path.exists():
        # Fallback defaults only if csv is missing
        return {"ap_hi": 120, "ap_lo": 80, "cholesterol": 1, "gluc": 1}

    df = pd.read_csv(csv_path, sep=";")

    # Apply same cleaning rules as training
    mask = (
        df["height"].between(120, 220) &
        df["weight"].between(30, 200) &
        df["ap_hi"].between(70, 260) &
        df["ap_lo"].between(40, 200) &
        (df["ap_hi"] > df["ap_lo"]) &
        df["age"].between(365 * 18, 365 * 80)
    )
    df = df.loc[mask].copy()

    typicals = {
        "ap_hi": int(df["ap_hi"].median()),
        "ap_lo": int(df["ap_lo"].median()),
        "cholesterol": int(df["cholesterol"].mode().iloc[0]),
        "gluc": int(df["gluc"].mode().iloc[0]),
    }
    return typicals

TYPICALS = compute_typicals_from_csv(BASE_DIR / "cardio_train.csv")

# ---- API input (allow unknowns for 4 fields) ----
class InputData(BaseModel):
    gender: int
    age: int
    height: float
    weight: float
    ap_hi: Optional[int] = None
    ap_lo: Optional[int] = None
    cholesterol: Optional[int] = None
    gluc: Optional[int] = None
    smoke: int
    alco: int
    active: int

def advice_text(p: float) -> str:
    # Demo banding aligned with your UI: <33%, 33-66%, >=66%
    if p < 0.33:
        return "Low (demo): keep a healthy lifestyle and monitor your indicators."
    if p < 0.66:
        return "Moderate (demo): consider improving lifestyle and monitoring blood pressure, cholesterol, and glucose."
    return "Higher (demo): if you are concerned or have symptoms, consider consulting a healthcare professional for proper evaluation."

def make_features(d: InputData):
    imputed: List[str] = []

    ap_hi = d.ap_hi
    if ap_hi is None:
        ap_hi = TYPICALS["ap_hi"]
        imputed.append("Systolic BP (ap_hi)")

    ap_lo = d.ap_lo
    if ap_lo is None:
        ap_lo = TYPICALS["ap_lo"]
        imputed.append("Diastolic BP (ap_lo)")

    cholesterol = d.cholesterol
    if cholesterol is None:
        cholesterol = TYPICALS["cholesterol"]
        imputed.append("Cholesterol")

    gluc = d.gluc
    if gluc is None:
        gluc = TYPICALS["gluc"]
        imputed.append("Glucose")

    df = pd.DataFrame([{
        "gender": d.gender,
        "height": d.height,
        "weight": d.weight,
        "ap_hi": int(ap_hi),
        "ap_lo": int(ap_lo),
        "cholesterol": int(cholesterol),
        "gluc": int(gluc),
        "smoke": int(d.smoke),
        "alco": int(d.alco),
        "active": int(d.active),
        "age_years": float(d.age),
    }])

    # Feature engineering (same as training NOFS script)
    df["bmi"] = df["weight"] / ((df["height"] / 100.0) ** 2)
    df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
    df["map"] = df["ap_lo"] + (df["pulse_pressure"] / 3.0)

    # Clipping (same as training)
    df["bmi"] = df["bmi"].clip(10, 60)
    df["pulse_pressure"] = df["pulse_pressure"].clip(10, 150)
    df["map"] = df["map"].clip(40, 200)

    # One-hot (drop_first=True)
    for c in ["gender", "cholesterol", "gluc"]:
        df[c] = df[c].astype("category")

    df = pd.get_dummies(df, columns=["gender", "cholesterol", "gluc"], drop_first=True)

    # Align columns to training
    for col in columns_after_dummies:
        if col not in df.columns:
            df[col] = 0
    df = df[columns_after_dummies]

    return df, imputed

@app.post("/predict")
def predict(data: InputData) -> Dict[str, Any]:
    X, imputed = make_features(data)
    proba = float(model.predict_proba(X)[0][1])

    return {
        "probability": proba,
        "imputed": imputed,
        "advice": advice_text(proba),
        "disclaimer": "This is a machine-learning demo and not medical advice."
    }
