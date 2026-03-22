import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.preprocessing import LabelEncoder
import joblib


# -----------------------------------------------
# Load dataset
# -----------------------------------------------
df = pd.read_csv("data/mental_health.csv")
df = df.dropna()


# -----------------------------------------------
# Encode all required columns
# -----------------------------------------------
le = LabelEncoder()

encode_cols = [
    "Days_Indoors", "Growing_Stress", "Changes_Habits",
    "Mental_Health_History", "Mood_Swings", "Coping_Struggles",
    "Work_Interest", "Social_Weakness", "family_history"
]

for col in encode_cols:
    df[col] = le.fit_transform(df[col].astype(str))


# -----------------------------------------------
# Create Psychological Risk Label
# -----------------------------------------------
df["risk_score"] = (
    0.4 * df["Growing_Stress"] +
    0.3 * df["Mood_Swings"] +
    0.3 * df["Coping_Struggles"]
)

def classify_risk(score):
    if score < 0.6:
        return 0    # Low Risk
    elif score < 1.3:
        return 1    # Moderate Risk
    else:
        return 2    # High Risk

df["risk_level"] = df["risk_score"].apply(classify_risk)


# -----------------------------------------------
# Features — matches exactly what app.py collects
# -----------------------------------------------
features = [
    "Days_Indoors",
    "Changes_Habits",
    "Mental_Health_History",
    "Mood_Swings",
    "Coping_Struggles",
    "Work_Interest",
    "Social_Weakness",
    "family_history"
]

X = df[features]
y = df["risk_level"]


# -----------------------------------------------
# Train / Test Split (80:20)
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# -----------------------------------------------
# Train Random Forest Classifier
# -----------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)


# -----------------------------------------------
# Evaluate Model
# -----------------------------------------------
y_pred = model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall    = recall_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print("=" * 45)
print("       RANDOM FOREST MODEL RESULTS")
print("=" * 45)
print(f"  Accuracy  : {accuracy  * 100:.2f}%")
print(f"  Precision : {precision * 100:.2f}%")
print(f"  Recall    : {recall    * 100:.2f}%")
print(f"  F1-Score  : {f1        * 100:.2f}%")
print("=" * 45)
print()
print("Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Low Risk", "Moderate Risk", "High Risk"]
))


# -----------------------------------------------
# Save trained model
# -----------------------------------------------
joblib.dump(model, "models/behavior_model.pkl")

print("Behavior model trained and saved successfully.")