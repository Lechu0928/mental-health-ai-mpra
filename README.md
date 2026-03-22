# 🧠 M-PRA: Multimodal Psychological Risk Assessment

An AI-based browser system that detects psychological risk using 
three combined signals — behavioral, conversational, and facial.

## 🎯 Accuracy: 95.11%

## 🛠️ Tech Stack
- Python | Scikit-learn | TensorFlow | NLTK | Streamlit
- Random Forest | CNN (FER-2013) | VADER Sentiment Analysis

## 📊 How It Works
1. **Behavioral Module** — Random Forest on 292,364 survey records
2. **Conversational Module** — VADER sentiment analysis via chatbot
3. **Facial Module** — CNN trained on FER-2013 facial expressions
4. **Fusion** — Weighted rule-based mechanism (0.4 / 0.3 / 0.3)

## 📁 Dataset
- Mental Health Dataset: [Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/mental-health-dataset)
- FER-2013: Available on Kaggle

## 🚀 Run the App
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 👩‍💻 Author
Lakshmi Soundarya M — MSc Data Science, Kalasalingam University
