🚀 Real-Time Credit Card Fraud Detection with MLOps
📌 Overview

Production-ready fraud detection system with:

XGBoost imbalance-aware model

Real-time FastAPI scoring API

Prediction logging

Model monitoring dashboard

Drift detection logic

🧠 Tech Stack

Python

XGBoost

FastAPI

Streamlit

Scikit-learn

Evidently

Docker (optional)

📊 Model Performance

ROC-AUC: 0.984

Fraud Recall: 96%

Precision: 92%

⚙️ Project Structure
fraud-detection-mlops/
│
├── data/
├── models/
├── src/
│   ├── train.py
│   ├── api.py
│   ├── monitor.py
├── dashboard/
│   └── app.py
├── requirements.txt
└── README.md
▶️ How to Run

Train model:

python src/train.py

Start API:

python -m uvicorn src.api:app --reload

Run dashboard:

streamlit run dashboard/app.py