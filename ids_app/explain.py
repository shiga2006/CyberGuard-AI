"""
explain.py — SHAP Explainability Module
========================================
Wraps the XGBoost model with SHAP's TreeExplainer to produce:
  - Raw SHAP values per sample
  - Top-N contributing features (ranked by |SHAP value|)
  - Summary plot  (feature importance across a dataset)
  - Force plot    (single-sample breakdown)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (safe for Streamlit)
import matplotlib.pyplot as plt
import shap

# Re-use the already-loaded model & feature names from predict.py
from ids_app.predict import _model, FEATURE_NAMES

# ── Build explainer (cached once) ─────────────────────────────────────────────
_explainer = shap.TreeExplainer(_model)


# ── Public API ────────────────────────────────────────────────────────────────

def get_shap_values(X: pd.DataFrame) -> np.ndarray:
    """
    Compute SHAP values for a DataFrame of samples.

    Returns
    -------
    np.ndarray  shape (n_samples, n_features)
        SHAP values for the *positive* class (Attack = 1).
    """
    sv = _explainer.shap_values(X)
    # TreeExplainer returns a list [class0_vals, class1_vals] for binary classifiers
    if isinstance(sv, list):
        return sv[1]      # Attack class
    return sv


def get_top_features(shap_vals: np.ndarray,
                     feature_names: list = None,
                     n: int = 5) -> list:
    """
    Return the top-N features sorted by mean |SHAP value|.

    Parameters
    ----------
    shap_vals    : np.ndarray  (n_samples, n_features) or (n_features,)
    feature_names: list of str — defaults to FEATURE_NAMES
    n            : int — how many top features to return

    Returns
    -------
    list of dicts  [{"feature": str, "shap_value": float}, …]
    """
    names = feature_names or FEATURE_NAMES

    # Handle single-sample (1-D) input
    vals = np.array(shap_vals)
    if vals.ndim == 1:
        importance = np.abs(vals)
    else:
        importance = np.abs(vals).mean(axis=0)

    # Pair feature names with importances and sort
    pairs = sorted(zip(names, importance), key=lambda x: x[1], reverse=True)
    return [{"feature": f, "shap_value": round(float(v), 6)} for f, v in pairs[:n]]


def plot_summary(shap_vals: np.ndarray,
                 X: pd.DataFrame,
                 max_display: int = 15) -> plt.Figure:
    """
    Generate a SHAP beeswarm / dot summary plot.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.sca(ax)
    shap.summary_plot(
        shap_vals,
        X,
        feature_names=list(X.columns),
        max_display=max_display,
        show=False,
        plot_type="dot",
    )
    plt.title("SHAP Feature Importance – Summary Plot", fontsize=13, pad=12)
    plt.tight_layout()
    return fig


def plot_bar(shap_vals: np.ndarray,
             feature_names: list = None,
             max_display: int = 15) -> plt.Figure:
    """
    Generate a bar chart of mean |SHAP| feature importances.

    Returns
    -------
    matplotlib.figure.Figure
    """
    names = feature_names or FEATURE_NAMES
    vals  = np.array(shap_vals)
    if vals.ndim == 1:
        importance = np.abs(vals)
    else:
        importance = np.abs(vals).mean(axis=0)

    # Sort and trim
    pairs = sorted(zip(names, importance), key=lambda x: x[1], reverse=True)
    pairs = pairs[:max_display]
    feat_names, feat_vals = zip(*pairs)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e74c3c" if v > np.mean(feat_vals) else "#3498db" for v in feat_vals]
    bars = ax.barh(list(reversed(feat_names)), list(reversed(feat_vals)),
                   color=list(reversed(colors)), edgecolor="none", height=0.6)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
    ax.set_title("Top Feature Contributions (SHAP)", fontsize=13, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_force(shap_vals: np.ndarray,
               X: pd.DataFrame,
               idx: int = 0) -> plt.Figure:
    """
    Render a SHAP force plot for sample at index `idx` as a matplotlib figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    shap.initjs()
    expected_value = _explainer.expected_value
    # For binary classifiers, expected_value may be a list
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = expected_value[1]

    sample_shap  = shap_vals[idx] if shap_vals.ndim > 1 else shap_vals
    sample_feats = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]

    # Render as matplotlib figure
    fig = plt.figure(figsize=(14, 3))
    shap.plots.waterfall(
        shap.Explanation(
            values          = sample_shap,
            base_values     = expected_value,
            data            = sample_feats.values if hasattr(sample_feats, "values") else sample_feats,
            feature_names   = list(X.columns) if isinstance(X, pd.DataFrame) else FEATURE_NAMES,
        ),
        show=False,
    )
    plt.tight_layout()
    return fig


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic data with correct feature count
    n_features = len(FEATURE_NAMES)
    X_test = pd.DataFrame(
        np.random.rand(5, n_features),
        columns=FEATURE_NAMES
    )
    sv = get_shap_values(X_test)
    print("SHAP values shape:", sv.shape)
    top = get_top_features(sv)
    print("Top 5 features:")
    for item in top:
        print(f"  {item['feature']}: {item['shap_value']}")
