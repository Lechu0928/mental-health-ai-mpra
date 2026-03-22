# backend/conversation_engine.py

import random
from backend.sentiment_analysis import analyze_sentiment
from backend.conversation_sentiment import analyze_response


# --------------------------------
# QUESTION BANK
# --------------------------------

question_bank = {

    "low": {

        "mood": [
            "How has your mood been recently?",
            "Do you generally feel positive during the day?",
            "What activities usually make you feel happy?"
        ],

        "motivation": [
            "Do you feel motivated to complete your daily tasks?",
            "Do you usually feel energetic during the day?",
            "How motivated do you feel when starting new tasks?"
        ],

        "social": [
            "How often do you interact with friends or family?",
            "Do social interactions usually make you feel better?",
            "Do you enjoy spending time with people around you?"
        ]
    },


    "medium": {

        "stress": [
            "Do you feel overwhelmed by responsibilities lately?",
            "Has your workload been stressful recently?",
            "Do you feel pressure from daily tasks?"
        ],

        "concentration": [
            "Do you find it difficult to concentrate on tasks?",
            "Do you feel distracted during work or study?",
            "Do you sometimes struggle to stay focused?"
        ],

        "routine": [
            "Have you noticed changes in your daily routine?",
            "Do you feel your sleep schedule has changed?",
            "Do you feel your daily habits have become irregular?"
        ]
    },


    "high": {

        "hopelessness": [
            "Do you often feel hopeless or emotionally drained?",
            "Do you sometimes feel that things may not improve?",
            "Do you feel discouraged about the future?"
        ],

        "isolation": [
            "Do you feel isolated even when people are around you?",
            "Do you sometimes avoid interacting with others?",
            "Do you feel disconnected from people around you?"
        ],

        "exhaustion": [
            "Do you struggle to find motivation for daily activities?",
            "Do you feel mentally exhausted during the day?",
            "Do you feel drained even after resting?"
        ]
    }
}


# --------------------------------
# GET QUESTIONS
# --------------------------------
def get_questions(behavior_risk):

    if behavior_risk == 0:
        level = "low"

    elif behavior_risk == 1:
        level = "medium"

    else:
        level = "high"


    questions = []

    # select one question from each dimension
    for dimension in question_bank[level]:

        # randomly select 2 questions per dimension
        selected = random.sample(question_bank[level][dimension], 2)

        questions.extend(selected)
    return questions


# --------------------------------
# RUN CONVERSATION
# --------------------------------
def run_conversation(behavior_risk):

    questions = get_questions(behavior_risk)

    print("\nPsychological Check-In Chatbot\n")

    risk_scores = []

    for question in questions:

        print("Bot:", question)

        answer = input("You: ")

        score = analyze_response(answer)

        risk_scores.append(score)

    conversation_risk = sum(risk_scores) / len(risk_scores)

    return conversation_risk