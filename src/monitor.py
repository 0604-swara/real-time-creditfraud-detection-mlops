import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import os

def generate_drift_report():
    # Reference = training data
    reference_data = pd.read_csv("data/creditcard.csv")
    reference_data = reference_data.drop("Class", axis=1)

    # Current = simulated live data
    if not os.path.exists("logs/predictions_log.csv"):
        print("No live prediction data found.")
        return

    current_data = pd.read_csv("data/creditcard.csv").drop("Class", axis=1).sample(1000)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_data,
               current_data=current_data)

    os.makedirs("dashboard", exist_ok=True)
    report.save_html("dashboard/drift_report.html")

    print("Drift report generated!")