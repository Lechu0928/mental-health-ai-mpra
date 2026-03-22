# backend/risk_fusion.py

import joblib
import numpy as np
import pandas as pd

from backend.conversation_engine import run_conversation
from backend.facial_emotion import detect_emotion


# -----------------------------
# Load Models
# -----------------------------

behavior_model = joblib.load("models/behavior_model.pkl")


# -----------------------------
# Rule-Based Fusion Class
# -----------------------------

class RuleBasedFusion:
    """
    Weighted rule-based fusion model.
    Combines behavioral, conversational, and facial risk scores
    using a fixed weighted formula.

    Weights:
        Behavioral    : 0.4  (most reliable - trained on 292,364 records)
        Conversational: 0.3  (VADER lexicon-based sentiment)
        Facial        : 0.3  (CNN on FER-2013)

    Thresholds:
        Low Risk      : score < 0.7
        Moderate Risk : 0.7 <= score < 1.4
        High Risk     : score >= 1.4
    """

    def predict(self, X):
        """
        X: DataFrame or array-like of shape (n_samples, 3)
           columns: [behavior_risk (0-2), conversation_risk (0-2), emotion_risk (0-2)]
        Returns: array of labels (0=Low, 1=Moderate, 2=High)
        """
        if hasattr(X, "values"):
            X = X.values
        results = []
        for row in X:
            behavior, conversation, emotion = row[0], row[1], row[2]
            score = 0.4 * behavior + 0.3 * conversation + 0.3 * emotion
            if score < 0.7:
                results.append(0)
            elif score < 1.4:
                results.append(1)
            else:
                results.append(2)
        return np.array(results)

    def predict_single(self, behavior, conversation, emotion):
        """
        Returns (label, score, category_string)
        """
        score = 0.4 * behavior + 0.3 * conversation + 0.3 * emotion
        if score < 0.7:
            return 0, round(score, 4), "Low Risk"
        elif score < 1.4:
            return 1, round(score, 4), "Moderate Risk"
        else:
            return 2, round(score, 4), "High Risk"


# Instantiate fusion model
fusion_model = RuleBasedFusion()


# -----------------------------
# Behavior Input
# -----------------------------

def get_user_behavior():

    print("\nPlease answer the following behavioral questions\n")

    days_indoors      = int(input("Days spent indoors (0-5): "))
    growing_stress    = int(input("Growing stress (0=No, 1=Maybe, 2=Yes): "))
    changes_habits    = int(input("Changes in habits (0=No, 1=Yes): "))
    mood_swings       = int(input("Mood swings (0=Low, 1=Medium, 2=High): "))
    coping_struggles  = int(input("Coping struggles (0=No, 1=Yes): "))
    work_interest     = int(input("Work interest (0=Low, 1=Medium, 2=High): "))
    social_weakness   = int(input("Social weakness (0=No, 1=Yes): "))

    data = pd.DataFrame([[
        days_indoors,
        growing_stress,
        changes_habits,
        mood_swings,
        coping_struggles,
        work_interest,
        social_weakness
    ]], columns=[
        "Days_Indoors",
        "Growing_Stress",
        "Changes_Habits",
        "Mood_Swings",
        "Coping_Struggles",
        "Work_Interest",
        "Social_Weakness"
    ])

    return data


# -----------------------------
# Behavior Risk Prediction
# -----------------------------

def behavior_prediction():

    user_data = get_user_behavior()
    risk = behavior_model.predict(user_data)[0]
    print("\nBehavior Risk Level:", risk)
    return risk


# -----------------------------
# Emotion → Risk Mapping
# -----------------------------

def emotion_to_risk(emotion_label):

    emotion_map = {
        "Happy"  : 0,
        "Neutral": 0,
        "Surprise": 1,
        "Sad"    : 2,
        "Fear"   : 2,
        "Angry"  : 2,
        "Disgust": 2
    }

    return emotion_map.get(emotion_label, 1)


# -----------------------------
# Fusion Model (Rule-Based)
# -----------------------------

def fuse_risk_ml(behavior_risk, conversation_risk, emotion_risk):
    """
    Fuses three module outputs into a final risk classification
    using a weighted rule-based formula.
    No change to interface — drop-in replacement for ML fusion.
    """

    fusion_input = pd.DataFrame([[
        behavior_risk,
        conversation_risk,
        emotion_risk
    ]], columns=[
        "behavior_risk",
        "conversation_risk",
        "emotion_risk"
    ])

    final_label = fusion_model.predict(fusion_input)[0]
    return final_label


# -----------------------------
# Risk Interpretation
# -----------------------------

def interpret_risk(label):

    if label == 0:
        return "LOW RISK"
    elif label == 1:
        return "MODERATE RISK"
    else:
        return "HIGH RISK"


# -----------------------------
# Recommendation System
# -----------------------------

def recommendation(risk_label):

    if risk_label == "LOW RISK":
        return """
You appear to be mentally stable.

Recommendations:
• Continue maintaining your daily routine  
• Stay connected with friends and family  
• Practice relaxation techniques  
• Maintain good sleep and exercise habits  
"""

    elif risk_label == "MODERATE RISK":
        return """
You may be experiencing moderate mental stress.

Recommendations:
• Try meditation or mindfulness exercises  
• Talk with people you trust  
• Take breaks from stressful activities  
• Engage in hobbies that relax your mind  
"""

    else:
        return """
Your responses indicate a high level of psychological distress.

Recommendations:
• Consider speaking with a mental health professional  
• Reach out to trusted friends or family members  
• Avoid isolating yourself  
• If distress persists, consult a doctor or counselor  
"""


# -----------------------------
# Confidence Score
# -----------------------------

def confidence_score(behavior_risk, conversation_risk, emotion_risk):

    score = (behavior_risk + conversation_risk + emotion_risk) / 3
    confidence = (1 - abs(score - 1)) * 100
    return round(confidence, 2)


# -----------------------------
# Risk Level → Gauge Score
# -----------------------------

def risk_to_score(label):

    mapping = {
        "LOW RISK"     : 30,
        "MODERATE RISK": 60,
        "HIGH RISK"    : 90
    }

    return mapping.get(label, 50)


# -----------------------------
# Run Complete System
# -----------------------------

def run_system():

    print("\n========== Psychological Risk Detection System ==========\n")

    # Module 1 — Behavior
    behavior_risk = behavior_prediction()

    # Module 2 — Conversation
    conversation_risk = run_conversation(behavior_risk)
    print("\nConversation Risk Score:", round(conversation_risk, 2))

    # Module 3 — Facial Emotion
    emotion_label = detect_emotion()
    emotion_risk  = emotion_to_risk(emotion_label)
    print("\nDetected Facial Emotion:", emotion_label)
    print("Emotion Risk Score     :", emotion_risk)

    # Module 4 — Rule-Based Fusion
    final_label = fuse_risk_ml(behavior_risk, conversation_risk, emotion_risk)
    result      = interpret_risk(final_label)

    print("\n===============================")
    print("FINAL MENTAL HEALTH RISK:", result)
    print("===============================")

    advice = recommendation(result)
    print(advice)


# -----------------------------
# Run Program
# -----------------------------

if __name__ == "__main__":
    run_system()