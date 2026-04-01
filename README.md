# 🛡️ CyberGuard AI — Confidence-Aware Explainable IDS

> A production-style Intrusion Detection System built around a trained XGBoost model.
> Combines **confidence scoring**, **SHAP explainability**, an **AI security agent**,
> a **Streamlit dashboard**, and a **FastAPI REST API** — all without retraining the model.

---

## 📁 Project Structure

```
CCP 5/
├── models/
│   ├── ids_xgboost_model.pkl    ← Your trained model
│   └── scaler.pkl               ← (Optional) feature scaler
├── app/
│   ├── __init__.py
│   ├── predict.py               ← Prediction module
│   ├── explain.py               ← SHAP explainability
│   ├── agent.py                 ← AI security agent
│   └── logger.py                ← CSV logging system
├── dashboard/
│   └── app.py                   ← Streamlit dashboard
├── api/
│   ├── __init__.py
│   └── main.py                  ← FastAPI backend
├── logs/
│   └── attack_logs.csv          ← Auto-created on first prediction
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Install Dependencies

```powershell
cd "c:\Users\livin\OneDrive\Desktop\CCP 5"
pip install -r requirements.txt
```

### 2. (Optional) Add Scaler
If you have `scaler.pkl`, copy it into `models/`:
```powershell
Copy-Item scaler.pkl models\scaler.pkl
```

---

## 🚀 Running the System

### Option A — Streamlit Dashboard (Recommended)

```powershell
cd "c:\Users\livin\OneDrive\Desktop\CCP 5"
$env:PYTHONPATH = "c:\Users\livin\OneDrive\Desktop\CCP 5"
python -m streamlit run dashboard/app.py
```

Opens at: **http://localhost:8501**

#### Dashboard Pages:
| Page | Description |
|------|-------------|
| 📂 Upload & Predict | Upload CSV → batch predictions → AI report |
| 📊 Analytics | Confusion matrix, accuracy, traffic distribution |
| 🔍 Explainability | SHAP summary + waterfall plots |
| 📡 Monitoring | Daily logs, attack frequency, live stats |

---

### Option B — FastAPI REST API

```powershell
cd "c:\Users\livin\OneDrive\Desktop\CCP 5"
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API docs at: **http://localhost:8000/docs**

#### Endpoints:

| Method | Route | Description |
|--------|-------|-------------|
| `GET`  | `/health` | Health check |
| `POST` | `/predict` | Run IDS prediction |
| `GET`  | `/metrics` | Monitoring stats |
| `GET`  | `/logs` | Recent prediction logs |

#### Example `/predict` request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"Flow_Duration": 0.12, "SYN_Flag_Count": 5}}'
```

#### Example response:
```json
{
  "prediction": 1,
  "label": "Attack",
  "confidence": 0.914,
  "severity": "CRITICAL",
  "top_features": [
    {"feature": "SYN_Flag_Count", "shap_value": 0.842}
  ],
  "reasons": ["Elevated SYN packet rate — potential SYN flood / DoS attack"],
  "recommended_actions": ["🚫 Block the source IP immediately at the firewall"],
  "summary": "⚠️ [CRITICAL] Attack detected with 91.4% confidence."
}
```

---

## 🧪 Quick Test

```powershell
cd "c:\Users\livin\OneDrive\Desktop\CCP 5"
python app/predict.py
python app/agent.py
```

---

## 📋 Module Reference

| Module | Function | Description |
|--------|----------|-------------|
| `app.predict` | `predict(data)` | Returns prediction, label, confidence |
| `app.explain` | `get_shap_values(X)` | Returns SHAP values array |
| `app.explain` | `get_top_features(sv, names, n)` | Top-N SHAP features |
| `app.explain` | `plot_summary(sv, X)` | SHAP beeswarm figure |
| `app.explain` | `plot_bar(sv, names)` | Feature importance bar chart |
| `app.explain` | `plot_force(sv, X, idx)` | Waterfall plot for one sample |
| `app.agent`   | `generate_report(pred, conf, feats)` | AI security report dict |
| `app.agent`   | `format_report_text(report)` | Human-readable report string |
| `app.logger`  | `log_prediction(...)` | Append to CSV log |
| `app.logger`  | `get_metrics()` | Monitoring stats dict |

---

## 📦 Libraries Used

`xgboost` · `scikit-learn` · `joblib` · `pandas` · `numpy` ·
`shap` · `streamlit` · `fastapi` · `uvicorn` · `matplotlib` · `seaborn`
