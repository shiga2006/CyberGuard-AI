"""
logger.py — Prediction Logging System
=======================================
Appends every prediction to a CSV log file: logs/attack_logs.csv

Fields logged:
  - timestamp
  - prediction  (0 or 1)
  - label       ("Normal" or "Attack")
  - confidence  (0.0–1.0)
  - top_features (JSON string of top SHAP features)
"""

import os
import csv
import json
import threading
from datetime import datetime

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH  = os.path.join(BASE_DIR, "logs", "attack_logs.csv")

# CSV column headers
FIELDNAMES = ["timestamp", "prediction", "label", "confidence", "top_features"]

# Thread-safe write lock
_lock = threading.Lock()


def _ensure_log_file():
    """Create the CSV with a header row if it doesn't exist yet."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()


def log_prediction(prediction: int,
                   label: str,
                   confidence: float,
                   top_features: list) -> None:
    """
    Append one prediction record to the CSV log.

    Parameters
    ----------
    prediction   : int
    label        : str
    confidence   : float
    top_features : list of dicts from explain.get_top_features()
    """
    _ensure_log_file()
    row = {
        "timestamp"   : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction"  : prediction,
        "label"       : label,
        "confidence"  : round(confidence, 4),
        "top_features": json.dumps(top_features),
    }
    with _lock:
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writerow(row)


def read_logs() -> list:
    """
    Read all log records and return as a list of dicts.
    Returns an empty list if the log file doesn't exist.
    """
    _ensure_log_file()
    rows = []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def get_metrics() -> dict:
    """
    Compute summary monitoring metrics from the log file.

    Returns
    -------
    dict with:
        total_predictions, attack_count, normal_count,
        attack_frequency_pct, daily_counts (dict date→count)
    """
    rows = read_logs()
    total    = len(rows)
    attacks  = sum(1 for r in rows if r.get("prediction") == "1")
    normals  = total - attacks

    # Daily breakdown
    daily = {}
    for r in rows:
        date = r.get("timestamp", "")[:10]   # YYYY-MM-DD
        daily[date] = daily.get(date, 0) + 1

    return {
        "total_predictions"    : total,
        "attack_count"         : attacks,
        "normal_count"         : normals,
        "attack_frequency_pct" : round((attacks / total * 100) if total else 0, 1),
        "daily_counts"         : daily,
    }
