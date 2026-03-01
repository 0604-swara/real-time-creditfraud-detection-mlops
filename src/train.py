from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from preprocess import load_and_preprocess
import os
import numpy as np

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess("data/creditcard.csv")

# Calculate imbalance ratio
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

# XGBoost Model
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42
)

model.fit(X_train, y_train)

# Default predictions
preds = model.predict(X_test)

print("Classification Report (Threshold = 0.5):")
print(classification_report(y_test, preds))

# Probability predictions
probs = model.predict_proba(X_test)[:, 1]

# ROC-AUC
roc_score = roc_auc_score(y_test, probs)
print("ROC-AUC Score:", roc_score)

# Threshold tuning
threshold = 0.3
custom_preds = (probs > threshold).astype(int)

print(f"\nClassification Report (Threshold = {threshold}):")
print(classification_report(y_test, custom_preds))

# Save model
joblib.dump(model, "models/fraud_model.pkl")