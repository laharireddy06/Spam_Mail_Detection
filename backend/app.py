from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enables CORS

# Paths to models (in the same folder as this script)
BASE_DIR = os.path.dirname(__file__)  # Current folder
MODEL_PATH = os.path.join(BASE_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

# Check if model files exist
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError("Model or vectorizer file not found in the current folder!")

# Load models
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

@app.route("/")
def home():
    return "🚀 Spam Detector API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data or "text" not in data:
            return jsonify({"error": "No text provided"}), 400

        text = data["text"]
        X = vectorizer.transform([text])
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0].max()

        return jsonify({
            "prediction": "Spam" if pred == 1 else "Not Spam",
            "confidence": round(float(prob) * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Run Flask app on port 8000
    app.run(debug=True, host="0.0.0.0", port=8000)
