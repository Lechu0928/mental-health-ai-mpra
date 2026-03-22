# backend/sentiment_analysis.py

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# download once
nltk.download("vader_lexicon")

sia = SentimentIntensityAnalyzer()


def analyze_sentiment(text):
    """
    Returns sentiment class
    0 = positive
    1 = neutral
    2 = negative
    """

    score = sia.polarity_scores(text)["compound"]

    if score > 0.2:
        return 0

    elif score < -0.2:
        return 2

    else:
        return 1