from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon')

# Sample test responses — replace with your actual chatbot test responses
test_responses = [
    "I feel very sad and hopeless lately",
    "I am doing okay, managing fine",
    "Everything is great, I feel happy",
    "I can't sleep and feel very anxious",
    "I feel neutral about most things"
]

sia = SentimentIntensityAnalyzer()

correct = 0
results = []
for response in test_responses:
    score = sia.polarity_scores(response)['compound']
    if score <= -0.3:
        risk = "High"
    elif score <= 0.3:
        risk = "Moderate"
    else:
        risk = "Low"
    results.append({"text": response, "compound": round(score, 3), "risk": risk})
    print(f"Text: {response[:40]}...")
    print(f"  Compound: {score:.3f} → Risk: {risk}\n")