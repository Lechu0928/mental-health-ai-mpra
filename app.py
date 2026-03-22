import streamlit as st
import pandas as pd
import joblib

from backend.conversation_engine import get_questions
from backend.conversation_sentiment import analyze_response
from backend.facial_emotion import detect_emotion

from backend.risk_fusion import (
    emotion_to_risk,
    fuse_risk_ml,
    interpret_risk,
    recommendation,
    confidence_score
)

# Load model
behavior_model = joblib.load("models/behavior_model.pkl")

st.title("Multimodal Mental Health Risk Detection System")

st.write("""
This system analyzes mental health risk using three modalities:

• Behavioral analysis  
• Conversational sentiment analysis  
• Facial emotion recognition
""")

st.divider()

st.subheader("Assessment Progress")

# -------------------------
# SESSION STATE
# -------------------------

if "start" not in st.session_state:
    st.session_state.start = False

if "behavior_done" not in st.session_state:
    st.session_state.behavior_done = False

if "conversation_done" not in st.session_state:
    st.session_state.conversation_done = False

if "questions" not in st.session_state:
    st.session_state.questions = []

# -------------------------
# START BUTTON
# -------------------------

if st.button("Start Assessment"):
    st.session_state.start = True

# -------------------------
# BEHAVIOR MODULE
# -------------------------

if st.session_state.start:

    st.header("Behavior Analysis")

    days_indoors = st.slider("Days spent indoors", 0, 5)

    changes_habits = st.selectbox(
        "Changes in habits",
        ["No", "Yes", "Maybe"]
    )

    mental_health_history = st.selectbox(
        "Mental health history",
        ["No", "Yes", "Maybe"]
    )

    mood_swings = st.selectbox(
        "Mood swings",
        ["Low", "Medium", "High"]
    )

    coping_struggles = st.selectbox(
        "Coping struggles",
        ["No", "Yes"]
    )

    work_interest = st.selectbox(
        "Work interest",
        ["No", "Maybe", "Yes"]
    )

    social_weakness = st.selectbox(
        "Social weakness",
        ["No", "Yes", "Maybe"]
    )

    family_history = st.selectbox(
        "Family history of mental illness",
        ["No", "Yes"]
    )

    # Mapping
    yesno_maybe   = {"No": 0, "Maybe": 1, "Yes": 2}
    yesno         = {"No": 0, "Yes": 1}
    mood_map      = {"Low": 0, "Medium": 1, "High": 2}
    work_map      = {"No": 0, "Maybe": 1, "Yes": 2}

    behavior_data = pd.DataFrame([[
        days_indoors,
        yesno_maybe[changes_habits],
        yesno_maybe[mental_health_history],
        mood_map[mood_swings],
        yesno[coping_struggles],
        work_map[work_interest],
        yesno_maybe[social_weakness],
        yesno[family_history]
    ]], columns=[
        "Days_Indoors",
        "Changes_Habits",
        "Mental_Health_History",
        "Mood_Swings",
        "Coping_Struggles",
        "Work_Interest",
        "Social_Weakness",
        "family_history"
    ])

    if st.button("Run Behavior Analysis"):

        behavior_risk = behavior_model.predict(behavior_data)[0]

        st.session_state.behavior_risk = behavior_risk
        st.session_state.behavior_done = True
        st.session_state.questions = get_questions(behavior_risk)

        st.success("✅ Behavior Analysis Completed")
        st.subheader("Behavior Risk")
        st.write(behavior_risk)

# -------------------------
# CONVERSATION MODULE
# -------------------------

if st.session_state.behavior_done:

    st.subheader("Psychological Check-In Chatbot")

    questions = st.session_state.questions
    conversation_scores = []

    for i, question in enumerate(questions):

        answer = st.text_input(question, key=f"chat_{i}")

        if answer:
            score = analyze_response(answer)
            conversation_scores.append(score)

    if len(conversation_scores) == len(questions):

        conversation_risk = sum(conversation_scores) / len(conversation_scores)

        st.session_state.conversation_done = True
        st.session_state.conversation_risk = conversation_risk

        st.success("✅ Conversation Analysis Completed")
        st.subheader("Conversation Risk Score")
        st.write(round(conversation_risk, 2))

# -------------------------
# FACIAL EMOTION MODULE
# -------------------------

if st.session_state.conversation_done:

    st.subheader("Facial Emotion Detection")

    if st.button("Capture Facial Emotion"):

        emotion_label = detect_emotion()
        emotion_risk = emotion_to_risk(emotion_label)

        st.success("✅ Facial Emotion Detection Completed")

        st.write("Detected Emotion:", emotion_label)

        # -------------------------
        # FINAL FUSION MODEL
        # -------------------------

        final_label = fuse_risk_ml(
            st.session_state.behavior_risk,
            st.session_state.conversation_risk,
            emotion_risk
        )

        result = interpret_risk(final_label)

        st.success("✅ Risk Evaluation Completed")

        st.header("Mental Health Risk Dashboard")

        conf = confidence_score(
            st.session_state.behavior_risk,
            st.session_state.conversation_risk,
            emotion_risk
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Behavior Risk", st.session_state.behavior_risk)
            st.metric("Conversation Risk", round(st.session_state.conversation_risk, 2))

        with col2:
            st.metric("Facial Emotion", emotion_label)
            st.metric("Confidence Score", f"{conf}%")

        st.subheader("Final Mental Health Risk")
        st.success(result)

        advice = recommendation(result)

        st.subheader("Recommendations")

        if result == "LOW RISK":
            st.success(advice)

        elif result == "MODERATE RISK":
            st.warning(advice)

        else:
            st.error(advice)