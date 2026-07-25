"""
feature_engineering.py

Converts enterprise events into ML-ready features.
"""

from pathlib import Path

import pandas as pd


# =====================================================
# File Paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "synthetic"
    / "events_with_attacks.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "synthetic"
    / "features.csv"
)


# =====================================================
# Load Data
# =====================================================

events = pd.read_csv(INPUT_FILE)


# =====================================================
# Pivot Event Types
# =====================================================

event_counts = pd.crosstab(
    events["user_id"],
    events["event_type"],
)

event_counts.columns = [
    column.lower()
    for column in event_counts.columns
]


# =====================================================
# Risk Score
# =====================================================

risk_score = (
    events
    .groupby("user_id")["risk_score"]
    .max()
)


# =====================================================
# Label
# =====================================================

label = (
    events
    .groupby("user_id")["label"]
    .apply(
        lambda values:
        "Anomaly"
        if "Anomaly" in values.values
        else "Normal"
    )
)


# =====================================================
# Merge
# =====================================================

features = event_counts.copy()

features["risk_score"] = risk_score

features["label"] = label


features = features.reset_index()


# =====================================================
# Missing Columns
# =====================================================

required_columns = [
    "api",
    "file",
    "http",
    "logoff",
    "logon",
    "usb_connect",
    "usb_disconnect",
]

for column in required_columns:

    if column not in features.columns:

        features[column] = 0


features = features[
    [
        "user_id",
        "logon",
        "logoff",
        "http",
        "file",
        "api",
        "usb_connect",
        "usb_disconnect",
        "risk_score",
        "label",
    ]
]


# =====================================================
# Save
# =====================================================

features.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("=" * 60)
print("Feature Engineering Completed")
print("=" * 60)

print(f"Users : {len(features)}")

print(f"Saved : {OUTPUT_FILE}")

print("\nSample Features\n")

print(features.head(10))