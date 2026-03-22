# backend/train_fusion_model.py

import numpy as np
import joblib

class RuleBasedFusion:
    """
    Weighted rule-based fusion model.
    Combines behavioral, conversational, and facial risk scores
    using a fixed weighted formula.
    
    Weights:
        Behavioral   : 0.4  (most reliable - trained on 292K records)
        Conversational: 0.3 (VADER lexicon-based)
        Facial       : 0.3  (CNN on FER-2013)
    
    Thresholds:
        Low Risk      : score < 0.7
        Moderate Risk : 0.7 <= score < 1.4
        High Risk     : score >= 1.4
    """

    def predict(self, X):
        """
        X: array-like of shape (n_samples, 3)
           columns: [behavior_risk (0-2), conversation_risk (0-2), emotion_risk (0-2)]
        Returns: array of labels (0=Low, 1=Moderate, 2=High)
        """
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


# ----------------------------
# Validate with test cases
# ----------------------------
model = RuleBasedFusion()

test_cases = [
    [0, 0.0, 0],   # expected: Low
    [0, 0.5, 0],   # expected: Low
    [1, 1.0, 1],   # expected: Moderate
    [1, 1.5, 1],   # expected: Moderate
    [2, 2.0, 2],   # expected: High
    [2, 1.5, 2],   # expected: High
    [1, 0.0, 2],   # expected: Moderate
    [2, 0.0, 0],   # expected: Moderate
]

label_map = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}

print("=" * 55)
print("       RULE-BASED FUSION VALIDATION")
print("=" * 55)
for case in test_cases:
    label, score, category = model.predict_single(*case)
    print(f"  B={case[0]}, C={case[1]:.1f}, F={case[2]}  "
          f"→  score={score:.2f}  →  {category}")

# ----------------------------
# Save model
# ----------------------------
joblib.dump(model, "models/fusion_model.pkl")
print("\nFusion model saved successfully.")