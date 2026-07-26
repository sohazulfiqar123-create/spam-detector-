"""
╔══════════════════════════════════════════════════════════════╗
║           ADVANCED SPAM EMAIL DETECTION SYSTEM               ║
║           Powered by ML Ensemble + Flask UI                  ║
╚══════════════════════════════════════════════════════════════╝
"""

from flask import Flask, render_template, request, jsonify
import pickle
import os
from ml_engine import SpamDetector

app = Flask(__name__)

# ── Load pre-trained model on startup ────────────────────────
detector = SpamDetector()
MODEL_PATH = "models/spam_model.pkl"

if os.path.exists(MODEL_PATH):
    detector.load(MODEL_PATH)
    print("✅ Model loaded from disk.")
else:
    print("⚠️  No model found. Train first via /train endpoint or train_model.py")


# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    subject = data.get("subject", "")
    body    = data.get("body", "")
    sender  = data.get("sender", "")

    if not body and not subject:
        return jsonify({"error": "Please provide email content."}), 400

    result = detector.predict_full(subject, body, sender)
    return jsonify(result)


@app.route("/train", methods=["POST"])
def train():
    """Trigger model training from the UI."""
    metrics = detector.train_and_save(MODEL_PATH)
    return jsonify(metrics)


@app.route("/stats", methods=["GET"])
def stats():
    return jsonify(detector.get_stats())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
