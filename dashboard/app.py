import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
from sklearn.metrics import precision_score, recall_score, confusion_matrix

st.set_page_config(page_title="Fraud Detection — Model Monitor", layout="wide")
st.title("💳 Fraud Detection Model Monitoring Dashboard")

# =============================
# Load Model & Scaler
# =============================
@st.cache_resource
def load_model():
    model_path = os.path.join("models", "fraud_model.pkl")
    return joblib.load(model_path)

@st.cache_resource
def load_scaler():
    scaler_path = os.path.join("models", "scaler.pkl")
    return joblib.load(scaler_path)

model = load_model()
scaler = load_scaler()

# =============================
# Load Original Dataset (For Baseline Metrics)
# =============================
@st.cache_data
def load_data():
    data_path = os.path.join("data", "creditcard.csv")
    return pd.read_csv(data_path)

data = load_data()

# =============================
# Prepare Data
# =============================
X = data.drop("Class", axis=1)
y = data["Class"]

# IMPORTANT: scale before prediction
X_scaled = scaler.transform(X)
y_pred = model.predict(X_scaled)

precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)
fraud_rate = y_pred.mean()

# =============================
# KPI Section
# =============================
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", len(data))
col2.metric("Predicted Fraud Rate", f"{fraud_rate*100:.3f}%")
col3.metric("Model Precision", f"{precision:.2%}")
col4.metric("Model Recall", f"{recall:.2%}")

# =============================
# Confusion Matrix
# =============================
st.subheader("📊 Confusion Matrix")

cm = confusion_matrix(y, y_pred)

fig_cm, ax_cm = plt.subplots(figsize=(5, 4))  # Smaller size

cax = ax_cm.imshow(cm, cmap="Blues")

for (i, j), val in np.ndenumerate(cm):
    ax_cm.text(j, i, f"{val}", ha='center', va='center', fontsize=12)

ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
ax_cm.set_xticks([0, 1])
ax_cm.set_yticks([0, 1])

plt.colorbar(cax)

st.pyplot(fig_cm, use_container_width=True)

# =============================
# Live Monitoring From API Logs
# =============================
st.subheader("📈 Live Fraud Monitoring (From API Logs)")

log_path = os.path.join("logs", "predictions_log.csv")

if os.path.exists(log_path):

    logs = pd.read_csv(log_path)

    if not logs.empty:

        logs["timestamp"] = pd.to_datetime(logs["timestamp"])

        fraud_rate_live = logs["prediction"].mean() * 100
        st.metric("Live Fraud Rate", f"{fraud_rate_live:.3f}%")

        # Rolling fraud rate
        fig, ax = plt.subplots(figsize=(8, 3))

        ax.plot(logs["timestamp"],
                logs["prediction"].rolling(50).mean() * 100,
                linewidth=2)

        ax.set_ylabel("Rolling Fraud Rate (%)")
        ax.set_xlabel("Time")
        ax.grid(alpha=0.3)

        st.pyplot(fig, use_container_width=True)

        # Drift Alert Logic
        baseline_rate = fraud_rate * 100

        if fraud_rate_live > baseline_rate * 1.5:
            st.warning("⚠ Drift Detected — Fraud Rate Significantly Increased")
        else:
            st.success("✅ Fraud Rate Within Normal Range")

    else:
        st.info("Logs file exists but no predictions yet.")
else:
    st.info("No prediction logs found. Run API and simulate transactions.")

# =============================
# Upload New Data for Prediction
# =============================
st.subheader("📂 Upload New Transaction Data")

uploaded_file = st.file_uploader("Upload CSV file", type="csv")

if uploaded_file:

    new_data = pd.read_csv(uploaded_file)

    if "Class" in new_data.columns:
        new_data = new_data.drop("Class", axis=1)

    try:
        new_scaled = scaler.transform(new_data)
        preds = model.predict(new_scaled)

        fraud_percent = preds.mean() * 100

        st.write(f"Fraud detected in {fraud_percent:.3f}% of uploaded transactions.")
        st.write("Sample Predictions:")
        st.write(preds[:20])

    except Exception as e:
        st.error("Uploaded data does not match expected feature format.")
        st.error(str(e))