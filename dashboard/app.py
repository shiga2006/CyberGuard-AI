"""
dashboard/app.py — Streamlit IDS Dashboard
============================================
4-page interactive dashboard:
  Page 1: Upload & Predict   — upload CSV, view predictions with confidence
  Page 2: Analytics          — confusion matrix, accuracy, attack distribution
  Page 3: Explainability     — SHAP summary + force plots
  Page 4: Monitoring         — prediction counts, daily log timeline

Run with:
  streamlit run dashboard/app.py
"""

import sys
import os

# Ensure project root is importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import json
import time
from datetime import datetime

from ids_app.predict import predict, FEATURE_NAMES
from ids_app.explain import get_shap_values, get_top_features, plot_summary, plot_bar, plot_force
from ids_app.agent   import generate_report, format_report_text
from ids_app.logger  import log_prediction, read_logs, get_metrics

# ━━━━━━━━━━━━━━━━━━━━━━ PAGE CONFIG ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.set_page_config(
    page_title = "IDS Dashboard — CyberGuard AI",
    page_icon  = "🛡️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ━━━━━━━━━━━━━━━━━━━━━━ GLOBAL CSS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.markdown("""
<style>
/* ── Google Font ─────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root theme ──────────────────────────────────────── */
:root {
    --bg-main:    #0d1117;
    --bg-card:    #161b22;
    --bg-card2:   #1c2230;
    --accent:     #58a6ff;
    --accent2:    #3fb950;
    --danger:     #f85149;
    --warning:    #d29922;
    --text-main:  #e6edf3;
    --text-muted: #8b949e;
    --border:     #30363d;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg-main);
    color: var(--text-main);
}

/* ── Sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

/* ── Metric cards ────────────────────────────────────── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover { transform: translateY(-2px); border-color: var(--accent); }
.metric-value { font-size: 2rem; font-weight: 700; color: var(--accent); }
.metric-label { font-size: 0.85rem; color: var(--text-muted); margin-top: 0.2rem; }

/* ── Attack badge ────────────────────────────────────── */
.badge-attack {
    background: rgba(248,81,73,0.15);
    color: var(--danger);
    border: 1px solid var(--danger);
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-normal {
    background: rgba(63,185,80,0.15);
    color: var(--accent2);
    border: 1px solid var(--accent2);
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.8rem;
    font-weight: 600;
}

/* ── Section headers ─────────────────────────────────── */
.section-header {
    font-size: 1.3rem;
    font-weight: 600;
    color: var(--text-main);
    border-left: 4px solid var(--accent);
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem;
}

/* ── Report box ──────────────────────────────────────── */
.report-box {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem;
    font-family: 'Courier New', monospace;
    font-size: 0.82rem;
    white-space: pre-wrap;
    line-height: 1.6;
    color: var(--text-main);
}

/* ── Confidence bar ──────────────────────────────────── */
.conf-bar-wrap { background: #21262d; border-radius: 6px; height: 10px; overflow: hidden; }
.conf-bar-fill { height: 10px; border-radius: 6px; transition: width 0.5s; }

/* ── Streamlit overrides ─────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.55rem 1.5rem;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }
div[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
.stProgress .st-bo { background-color: var(--accent); }
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━ SIDEBAR NAV ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 0.5rem 0 1.5rem;'>
        <span style='font-size:2.5rem;'>🛡️</span><br>
        <span style='font-size:1.3rem; font-weight:700; color:#58a6ff;'>CyberGuard AI</span><br>
        <span style='font-size:0.75rem; color:#8b949e;'>Intrusion Detection System</span>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📂  Upload & Predict",
         "📊  Analytics",
         "🔍  Explainability",
         "📡  Monitoring"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    metrics = get_metrics()
    st.markdown(f"""
    <div style='font-size:0.8rem; color:#8b949e;'>
    <b style='color:#e6edf3;'>Live Stats</b><br>
    🔢 Total predictions: <b style='color:#58a6ff;'>{metrics['total_predictions']}</b><br>
    🚨 Attacks detected: <b style='color:#f85149;'>{metrics['attack_count']}</b><br>
    ✅ Normal traffic: <b style='color:#3fb950;'>{metrics['normal_count']}</b><br>
    ⚠️ Attack rate: <b style='color:#d29922;'>{metrics['attack_frequency_pct']}%</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<span style='font-size:0.7rem; color:#8b949e;'>Model features: {len(FEATURE_NAMES)}</span>", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 1 — UPLOAD & PREDICT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if "📂  Upload & Predict" in page:
    st.markdown("<h1 style='color:#e6edf3;'>📂 Upload & Predict</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;'>Upload a CSV file of network traffic records to run batch predictions.</p>", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop your CSV file here",
        type=["csv"],
        help="CSV must contain numeric feature columns matching the model's feature space."
    )

    if uploaded:
        with st.spinner("Loading data…"):
            df_raw = pd.read_csv(uploaded)

        st.markdown(f"<div class='section-header'>Preview — {len(df_raw):,} rows × {len(df_raw.columns)} cols</div>", unsafe_allow_html=True)
        st.dataframe(df_raw.head(10), use_container_width=True)

        # Align to model feature space
        df_aligned = pd.DataFrame({
            f: df_raw[f] if f in df_raw.columns else 0.0
            for f in FEATURE_NAMES
        })

        if st.button("🚀  Run Predictions", key="run_pred"):
            progress = st.progress(0, text="Predicting…")
            results  = []
            shap_store = []

            batch_size = max(1, len(df_aligned) // 100)
            for i in range(0, len(df_aligned), batch_size):
                chunk = df_aligned.iloc[i : i + batch_size]
                chunk_res = predict(chunk)
                if isinstance(chunk_res, dict):
                    chunk_res = [chunk_res]

                # SHAP for this chunk
                try:
                    sv_chunk = get_shap_values(chunk)
                    for j, res in enumerate(chunk_res):
                        top_feats = get_top_features(sv_chunk[j:j+1], n=5)
                        shap_store.append(sv_chunk[j])
                        res["top_features"] = top_feats
                        log_prediction(res["prediction"], res["label"], res["confidence"], top_feats)
                        results.append(res)
                except Exception:
                    for res in chunk_res:
                        res["top_features"] = []
                        log_prediction(res["prediction"], res["label"], res["confidence"], [])
                        results.append(res)

                progress.progress(min((i + batch_size) / len(df_aligned), 1.0))

            progress.empty()
            st.session_state["results"]     = results
            st.session_state["df_aligned"]  = df_aligned
            st.session_state["shap_store"]  = shap_store

        # ── Display results ────────────────────────────────────────────────────
        if "results" in st.session_state:
            results = st.session_state["results"]
            attack_count = sum(1 for r in results if r["prediction"] == 1)
            normal_count = len(results) - attack_count

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""<div class='metric-card'>
                    <div class='metric-value'>{len(results):,}</div>
                    <div class='metric-label'>Total Predictions</div></div>""", unsafe_allow_html=True)
            with col2:
                st.markdown(f"""<div class='metric-card'>
                    <div class='metric-value' style='color:#f85149;'>{attack_count:,}</div>
                    <div class='metric-label'>Attacks Detected</div></div>""", unsafe_allow_html=True)
            with col3:
                st.markdown(f"""<div class='metric-card'>
                    <div class='metric-value' style='color:#3fb950;'>{normal_count:,}</div>
                    <div class='metric-label'>Normal Traffic</div></div>""", unsafe_allow_html=True)

            # Results table
            st.markdown("<div class='section-header'>Prediction Results</div>", unsafe_allow_html=True)
            result_df = pd.DataFrame([{
                "Row"        : i + 1,
                "Prediction" : r["label"],
                "Confidence" : f"{r['confidence']*100:.1f}%",
                "Top Feature": r["top_features"][0]["feature"] if r.get("top_features") else "—",
            } for i, r in enumerate(results)])

            # Color-map the dataframe
            def highlight_rows(row):
                color = "rgba(248,81,73,0.1)" if row["Prediction"] == "Attack" else "rgba(63,185,80,0.07)"
                return [f"background-color: {color}"] * len(row)

            st.dataframe(
                result_df.style.apply(highlight_rows, axis=1),
                use_container_width=True, height=400
            )

            # Download button
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️  Download Results CSV", csv_bytes, "predictions.csv", "text/csv")

            # Show agent report for a selected row
            st.markdown("<div class='section-header'>AI Security Report</div>", unsafe_allow_html=True)
            sel_idx = st.number_input("Select row for detailed report", min_value=1,
                                      max_value=len(results), value=1, step=1) - 1
            sel = results[sel_idx]
            report = generate_report(sel["prediction"], sel["confidence"], sel.get("top_features", []))
            st.markdown(f"<div class='report-box'>{format_report_text(report)}</div>", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 2 — ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

elif "📊  Analytics" in page:
    st.markdown("<h1 style='color:#e6edf3;'>📊 Analytics Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;'>Performance metrics and traffic distribution from logged predictions.</p>", unsafe_allow_html=True)

    # ── Known model performance ────────────────────────────────────────────────
    ACCURACY      = 0.946
    CM            = np.array([[17692, 908], [1881, 31054]])  # from user spec
    CLASS_LABELS  = ["Normal (0)", "Attack (1)"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>94.6%</div>
            <div class='metric-label'>Model Accuracy</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>0.97</div>
            <div class='metric-label'>Attack Precision</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>0.94</div>
            <div class='metric-label'>Attack Recall</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>0.90</div>
            <div class='metric-label'>Normal Precision</div></div>""", unsafe_allow_html=True)

    row1_col1, row1_col2 = st.columns(2)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    with row1_col1:
        st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
        fig_cm, ax = plt.subplots(figsize=(5, 4))
        fig_cm.patch.set_facecolor("#161b22")
        ax.set_facecolor("#161b22")
        sns.heatmap(
            CM, annot=True, fmt=",d",
            cmap="YlOrRd",
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            linewidths=0.5,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
        )
        ax.set_xlabel("Predicted Label", color="#e6edf3", fontsize=10)
        ax.set_ylabel("True Label", color="#e6edf3", fontsize=10)
        ax.set_title("Confusion Matrix", color="#e6edf3", fontsize=12, pad=12)
        ax.tick_params(colors="#8b949e")
        plt.tight_layout()
        st.pyplot(fig_cm)

    # ── Attack Distribution (log prediction data) ─────────────────────────────
    with row1_col2:
        st.markdown("<div class='section-header'>Attack Distribution</div>", unsafe_allow_html=True)
        mets = get_metrics()
        if mets["total_predictions"] > 0:
            dist_labels = ["Normal", "Attack"]
            dist_values = [mets["normal_count"], mets["attack_count"]]
            colors_pie  = ["#3fb950", "#f85149"]

            fig_pie, ax2 = plt.subplots(figsize=(5, 4))
            fig_pie.patch.set_facecolor("#161b22")
            ax2.set_facecolor("#161b22")
            wedges, texts, autotexts = ax2.pie(
                dist_values, labels=dist_labels, colors=colors_pie,
                autopct="%1.1f%%", startangle=140,
                wedgeprops=dict(width=0.55, edgecolor="#161b22"),
                textprops={"color": "#e6edf3", "fontsize": 11},
            )
            for at in autotexts:
                at.set_color("#ffffff"); at.set_fontweight("bold")
            ax2.set_title(f"Live Traffic Distribution\n({mets['total_predictions']:,} logged)", color="#e6edf3", fontsize=11)
            plt.tight_layout()
            st.pyplot(fig_pie)
        else:
            st.info("No predictions logged yet. Upload data on the Predict page first.")

    # ── Classification Report Bar ─────────────────────────────────────────────
    st.markdown("<div class='section-header'>Classification Report</div>", unsafe_allow_html=True)
    report_data = {
        "Metric"   : ["Precision", "Recall", "F1-Score"],
        "Normal"   : [0.90, 0.95, 0.925],
        "Attack"   : [0.97, 0.94, 0.955],
    }
    fig_bar, ax3 = plt.subplots(figsize=(8, 3.5))
    fig_bar.patch.set_facecolor("#161b22")
    ax3.set_facecolor("#161b22")

    x        = np.arange(3)
    width    = 0.3
    bars1 = ax3.bar(x - width/2, report_data["Normal"], width, label="Normal",
                    color="#3fb950", alpha=0.85, edgecolor="none")
    bars2 = ax3.bar(x + width/2, report_data["Attack"], width, label="Attack",
                    color="#f85149", alpha=0.85, edgecolor="none")
    ax3.set_xticks(x); ax3.set_xticklabels(report_data["Metric"], color="#e6edf3")
    ax3.set_ylim(0.8, 1.0); ax3.set_ylabel("Score", color="#e6edf3")
    ax3.set_title("Per-Class Performance", color="#e6edf3", fontsize=12)
    ax3.tick_params(colors="#8b949e"); ax3.legend(facecolor="#21262d", labelcolor="#e6edf3")
    ax3.spines[["top", "right"]].set_color("#30363d"); ax3.spines[["left","bottom"]].set_color("#30363d")
    ax3.yaxis.grid(True, color="#21262d", linewidth=0.8)

    for bar in [*bars1, *bars2]:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{bar.get_height():.2f}", ha="center", va="bottom",
                 color="#e6edf3", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_bar)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 3 — EXPLAINABILITY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

elif "🔍  Explainability" in page:
    st.markdown("<h1 style='color:#e6edf3;'>🔍 Explainability</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;'>SHAP-based explanations for model predictions.</p>", unsafe_allow_html=True)

    if "df_aligned" not in st.session_state or "shap_store" not in st.session_state:
        st.warning("⚠️ No prediction data available. Please upload a CSV on the **Upload & Predict** page first.")
    else:
        df_aligned  = st.session_state["df_aligned"]
        shap_store  = st.session_state["shap_store"]
        results     = st.session_state["results"]

        if len(shap_store) == 0:
            st.error("SHAP values could not be computed. Please re-run predictions.")
        else:
            shap_array = np.array(shap_store)

            # ── Summary Plot ───────────────────────────────────────────────────
            st.markdown("<div class='section-header'>SHAP — Feature Importance Bar Chart</div>", unsafe_allow_html=True)
            with st.spinner("Generating SHAP bar chart…"):
                fig_bar_shap = plot_bar(shap_array, feature_names=list(df_aligned.columns), max_display=15)
                fig_bar_shap.patch.set_facecolor("#161b22")
                fig_bar_shap.axes[0].set_facecolor("#161b22")
                fig_bar_shap.axes[0].tick_params(colors="#8b949e")
                fig_bar_shap.axes[0].set_xlabel("Mean |SHAP Value|", color="#e6edf3")
                fig_bar_shap.axes[0].set_title("Top Feature Contributions (SHAP)", color="#e6edf3")
                st.pyplot(fig_bar_shap)

            # ── Summary dotplot ────────────────────────────────────────────────
            st.markdown("<div class='section-header'>SHAP — Summary Dot Plot</div>", unsafe_allow_html=True)
            n_show = min(200, len(df_aligned))
            with st.spinner("Generating SHAP summary plot…"):
                try:
                    fig_sum = plot_summary(shap_array[:n_show], df_aligned.iloc[:n_show])
                    fig_sum.patch.set_facecolor("#161b22")
                    st.pyplot(fig_sum)
                except Exception as e:
                    st.error(f"Summary plot failed: {e}")

            # ── Force / Waterfall plot ─────────────────────────────────────────
            st.markdown("<div class='section-header'>SHAP — Waterfall Plot (Single Sample)</div>", unsafe_allow_html=True)
            sel_idx2 = st.slider("Select sample index", 0, len(results)-1, 0)
            with st.spinner("Generating waterfall plot…"):
                try:
                    fig_force = plot_force(shap_array, df_aligned, idx=sel_idx2)
                    fig_force.patch.set_facecolor("#161b22")
                    st.pyplot(fig_force)
                except Exception as e:
                    st.warning(f"Waterfall plot error: {e}")

            # ── Top SHAP Features Table ────────────────────────────────────────
            st.markdown("<div class='section-header'>Top Contributing Features</div>", unsafe_allow_html=True)
            top5 = get_top_features(shap_array, feature_names=list(df_aligned.columns), n=10)
            feat_df = pd.DataFrame(top5)
            feat_df.columns = ["Feature", "Mean |SHAP Value|"]
            feat_df.index   = feat_df.index + 1
            st.dataframe(feat_df, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 4 — MONITORING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

elif "📡  Monitoring" in page:
    st.markdown("<h1 style='color:#e6edf3;'>📡 Model Monitoring</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;'>Real-time prediction statistics and daily trend from the log file.</p>", unsafe_allow_html=True)

    mets = get_metrics()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{mets['total_predictions']:,}</div>
            <div class='metric-label'>Total Predictions</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value' style='color:#f85149;'>{mets['attack_count']:,}</div>
            <div class='metric-label'>Attacks Detected</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value' style='color:#3fb950;'>{mets['normal_count']:,}</div>
            <div class='metric-label'>Normal Traffic</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value' style='color:#d29922;'>{mets['attack_frequency_pct']}%</div>
            <div class='metric-label'>Attack Frequency</div></div>""", unsafe_allow_html=True)

    # ── Daily trend ────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Daily Prediction Volume</div>", unsafe_allow_html=True)
    daily = mets.get("daily_counts", {})
    if daily:
        dates  = sorted(daily.keys())
        counts = [daily[d] for d in dates]

        fig_daily, ax = plt.subplots(figsize=(10, 4))
        fig_daily.patch.set_facecolor("#161b22")
        ax.set_facecolor("#161b22")
        ax.fill_between(dates, counts, alpha=0.3, color="#58a6ff")
        ax.plot(dates, counts, color="#58a6ff", linewidth=2.5, marker="o", markersize=6)
        ax.set_xlabel("Date", color="#e6edf3"); ax.set_ylabel("Count", color="#e6edf3")
        ax.set_title("Daily Prediction Volume", color="#e6edf3", fontsize=12)
        ax.tick_params(colors="#8b949e", axis="both")
        ax.spines[["top","right"]].set_color("#30363d"); ax.spines[["left","bottom"]].set_color("#30363d")
        ax.yaxis.grid(True, color="#21262d", linewidth=0.8)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig_daily)
    else:
        st.info("No log data yet. Run predictions to see the daily trend.")

    # ── Raw log table ──────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Recent Prediction Logs</div>", unsafe_allow_html=True)
    logs = read_logs()
    if logs:
        log_df = pd.DataFrame(logs[-100:])
        log_df = log_df[["timestamp", "label", "confidence", "top_features"]]
        log_df.columns = ["Timestamp", "Label", "Confidence", "Top Features"]
        log_df.index   = range(1, len(log_df)+1)
        st.dataframe(log_df, use_container_width=True, height=350)
        csv_log = pd.DataFrame(logs).to_csv(index=False).encode("utf-8")
        st.download_button("⬇️  Export Full Log", csv_log, "attack_logs_export.csv", "text/csv")
    else:
        st.info("No logs yet.")

    if st.button("🔄  Refresh Stats"):
        st.rerun()
