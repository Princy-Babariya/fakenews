from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)
CORS(app)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))
ps = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = [word for word in text.split() if word not in stop_words]
    words = [ps.stem(word) for word in words]
    return " ".join(words)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data["text"]

    cleaned = preprocess_text(text)
    vector = vectorizer.transform([cleaned]).toarray()

    pred = model.predict(vector)[0]
    proba = model.predict_proba(vector)[0]

    real = float(proba[1] * 100)
    fake = float(proba[0] * 100)

    if pred == 1:
        result = "REAL"
        explanation = "The article follows standard journalistic patterns with balanced language and factual tone."
    else:
        result = "FAKE"
        explanation = "The content shows signs of sensational or misleading language patterns."

    return jsonify({
        "prediction": result,
        "real": real,
        "fake": fake,
        "confidence": max(real, fake),
        "explanation": explanation
    })

if __name__ == "__main__":
    app.run(debug=True)