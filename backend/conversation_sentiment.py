from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

nltk.download("vader_lexicon")

sia = SentimentIntensityAnalyzer()

def analyze_response(text):

    text = text.lower().strip()

    # direct risk words
    negative_words = [
        "yes",
        "often",
        "always",
        "very often",
        "usually",
        "everyday"
    ]

    positive_words = [
        "no",
        "not really",
        "rarely",
        "never"
    ]

    # rule-based detection first
    if text in negative_words:
        return 2

    if text in positive_words:
        return 0

    # fallback to sentiment model
    scores = sia.polarity_scores(text)
    compound = scores["compound"]

    if compound > 0.2:
        return 0
    elif compound > -0.2:
        return 1
    else:
        return 2