"""
ids_app/predict.py — Prediction Module
=======================================
Loads the trained XGBoost IDS model (and optional scaler) and exposes
a single `predict()` function that returns:
  - prediction  : int   (0 = Normal, 1 = Attack)
  - label       : str   ("Normal" or "Attack")
  - confidence  : float (probability of predicted class, 0.0–1.0)
"""

import os
import joblib
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "ids_xgboost_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

# ── Load model ────────────────────────────────────────────────────────────────
def load_model():
    """Load the XGBoost model from disk using joblib."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def load_scaler():
    """Load the feature scaler if it exists, otherwise return None."""
    if os.path.exists(SCALER_PATH):
        return joblib.load(SCALER_PATH)
    return None  # Gracefully handle missing scaler

# Eagerly load on import so every prediction call shares one instance
_model  = load_model()
_scaler = load_scaler()

# ── Feature names ─────────────────────────────────────────────────────────────
def get_feature_names() -> list:
    """
    Auto-detect feature names from the XGBoost model.
    Falls back to generic 'feature_0', 'feature_1', … names.
    """
    try:
        names = _model.get_booster().feature_names
        if names:
            return names
    except Exception:
        pass
    # Fallback: derive count from model internals
    try:
        n = _model.n_features_in_
        return [f"feature_{i}" for i in range(n)]
    except Exception:
        return [f"feature_{i}" for i in range(10)]

FEATURE_NAMES = get_feature_names()

# ── Core prediction function ──────────────────────────────────────────────────
def predict(data) -> dict:
    """
    Run a prediction on a single sample or a batch.

    Parameters
    ----------
    data : dict | pd.Series | pd.DataFrame | np.ndarray
        Network traffic feature values.  If a dict or Series, it is treated
        as a single sample; DataFrames and arrays are treated as batches.

    Returns
    -------
    dict (single sample) or list[dict] (batch)
        {
            "prediction"  : int,   # 0 = Normal, 1 = Attack
            "label"       : str,   # "Normal" or "Attack"
            "confidence"  : float  # probability of predicted class
        }
    """
    # ── Normalise input to a DataFrame ────────────────────────────────────────
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.Series):
        df = pd.DataFrame([data.to_dict()])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, np.ndarray):
        df = pd.DataFrame(data, columns=FEATURE_NAMES[:data.shape[1]])
    else:
        raise TypeError(f"Unsupported input type: {type(data)}")

    # ── Optional scaling ───────────────────────────────────────────────────────
    if _scaler is not None:
        try:
            df = pd.DataFrame(_scaler.transform(df), columns=df.columns)
        except Exception as e:
            print(f"[Warning] Scaler transform failed: {e}. Using raw features.")

    # ── Inference ──────────────────────────────────────────────────────────────
    preds   = _model.predict(df)
    probas  = _model.predict_proba(df)

    # ── Build results ──────────────────────────────────────────────────────────
    results = []
    for i, (pred, prob) in enumerate(zip(preds, probas)):
        pred_int   = int(pred)
        confidence = float(prob[pred_int])
        results.append({
            "prediction" : pred_int,
            "label"      : "Attack" if pred_int == 1 else "Normal",
            "confidence" : round(confidence, 4),
        })

    # Return a single dict for single-sample inputs
    return results[0] if len(results) == 1 else results


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Feature names detected:", FEATURE_NAMES[:5], "…")
    print("Scaler loaded:", _scaler is not None)

    # Build a zero-valued sample with correct feature count
    sample = {name: 0.0 for name in FEATURE_NAMES}
    result = predict(sample)
    print("\nSample prediction result:")
    for k, v in result.items():
        print(f"  {k}: {v}")
