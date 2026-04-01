"""
main.py — FastAPI REST API
===========================
Endpoints:
  POST /predict   — Run a prediction on JSON feature input
  GET  /health    — Health check
  GET  /metrics   — Aggregated monitoring metrics
  GET  /logs      — Return recent prediction logs

Run with:
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import sys
import os

# Ensure project root is on sys.path regardless of CWD
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional
import pandas as pd

from ids_app.predict  import predict, FEATURE_NAMES, _model
from ids_app.explain  import get_shap_values, get_top_features
from ids_app.agent    import generate_report
from ids_app.logger   import log_prediction, read_logs, get_metrics

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "IDS Prediction API",
    description = "Confidence-Aware Explainable Intrusion Detection System",
    version     = "1.0.0",
)

# Allow Streamlit (or any origin) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """
    Flexible schema: pass any feature key-value pairs.
    Unknown keys are silently dropped; missing features default to 0.
    """
    features: Dict[str, Any] = Field(
        ...,
        example={
            "Flow_Duration"       : 0.12,
            "SYN_Flag_Count"      : 5,
            "Fwd_Packets_per_s"   : 120.5,
        }
    )
    top_n_features: int = Field(default=5, ge=1, le=20)


class FeatureImportance(BaseModel):
    feature    : str
    shap_value : float


class PredictResponse(BaseModel):
    prediction          : int
    label               : str
    confidence          : float
    severity            : str
    top_features        : List[FeatureImportance]
    reasons             : List[str]
    recommended_actions : List[str]
    summary             : str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_input_df(features: Dict[str, Any]) -> pd.DataFrame:
    """
    Align the incoming feature dict to the model's expected feature columns.
    Missing features are filled with 0; extra features are dropped.
    """
    row = {f: features.get(f, 0.0) for f in FEATURE_NAMES}
    return pd.DataFrame([row])


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    """Returns API liveness status."""
    return {
        "status"       : "ok",
        "model_loaded" : _model is not None,
        "n_features"   : len(FEATURE_NAMES),
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_endpoint(request: PredictRequest):
    """
    Run IDS prediction on a single feature set.

    - Aligns input to model feature space
    - Returns prediction, confidence, SHAP top features, and agent report
    - Logs the result to attack_logs.csv
    """
    try:
        df = _build_input_df(request.features)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Feature alignment error: {e}")

    # 1. Prediction
    try:
        result = predict(df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    # 2. SHAP explanation
    try:
        shap_vals  = get_shap_values(df)
        top_feats  = get_top_features(shap_vals, n=request.top_n_features)
    except Exception as e:
        # Non-fatal — proceed without SHAP if it fails
        top_feats = []
        print(f"[Warning] SHAP error: {e}")

    # 3. Agent report
    report = generate_report(
        prediction   = result["prediction"],
        confidence   = result["confidence"],
        top_features = top_feats,
    )

    # 4. Log
    log_prediction(
        prediction   = result["prediction"],
        label        = result["label"],
        confidence   = result["confidence"],
        top_features = top_feats,
    )

    return PredictResponse(
        prediction          = result["prediction"],
        label               = result["label"],
        confidence          = result["confidence"],
        severity            = report["severity"],
        top_features        = [FeatureImportance(**f) for f in top_feats],
        reasons             = report["reasons"],
        recommended_actions = report["recommended_actions"],
        summary             = report["summary"],
    )


@app.get("/metrics", tags=["Monitoring"])
def metrics_endpoint():
    """
    Return aggregated prediction metrics from the log file.
    Useful for the dashboard monitoring page.
    """
    return get_metrics()


@app.get("/logs", tags=["Monitoring"])
def logs_endpoint(limit: int = 50):
    """
    Return the most recent prediction log records.
    """
    rows = read_logs()
    # Return latest `limit` rows (most recent last)
    return {"count": len(rows), "logs": rows[-limit:]}


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
