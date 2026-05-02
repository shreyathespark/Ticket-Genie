"""
api_prototype.py -- TicketGenie REST API

Flask-based API that accepts raw ticket text and returns:
  - Predicted issue-type / module
  - Priority level
  - Routing suggestion

Endpoints:
  POST /predict         Single ticket classification
  POST /predict/batch   Batch classification (list of tickets)
  GET  /health          Health check
  GET  /model-info      Model metadata
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

from utilities import preprocess_text, determine_priority, suggest_routing

# ── App Setup ──────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow requests from the demo UI

MODEL_PATH = "baseline_model.pkl"
model = None


def load_model():
    """Lazy-load the model on first request."""
    global model
    if model is None:
        model = joblib.load(MODEL_PATH)
    return model


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


@app.route("/model-info", methods=["GET"])
def model_info():
    m = load_model()
    tfidf = m.named_steps["tfidf"]
    clf = m.named_steps["clf"]
    return jsonify({
        "model_type": "TF-IDF + Logistic Regression",
        "n_features": tfidf.max_features,
        "n_classes": len(clf.classes_),
        "classes": clf.classes_.tolist(),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Classify a single ticket."""
    data = request.get_json(force=True)
    ticket_text = data.get("ticket_text", "")

    if not ticket_text.strip():
        return jsonify({"error": "ticket_text is required"}), 400

    m = load_model()
    cleaned = preprocess_text(ticket_text)
    predicted_module = m.predict([cleaned])[0]
    priority = determine_priority(ticket_text)
    routing = suggest_routing(predicted_module)

    return jsonify({
        "input_text": ticket_text,
        "ticket_category": predicted_module,
        "ticket_priority": priority,
        "routing_suggestion": routing,
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Classify multiple tickets at once."""
    data = request.get_json(force=True)
    tickets = data.get("tickets", [])

    if not tickets:
        return jsonify({"error": "tickets list is required"}), 400

    m = load_model()
    results = []
    for text in tickets:
        cleaned = preprocess_text(text)
        predicted_module = m.predict([cleaned])[0]
        priority = determine_priority(text)
        routing = suggest_routing(predicted_module)
        results.append({
            "input_text": text,
            "ticket_category": predicted_module,
            "ticket_priority": priority,
            "routing_suggestion": routing,
        })

    return jsonify({
        "count": len(results),
        "results": results,
        "timestamp": datetime.utcnow().isoformat(),
    })


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[*] TicketGenie API starting ...")
    print("    POST /predict        - Classify single ticket")
    print("    POST /predict/batch  - Classify multiple tickets")
    print("    GET  /health         - Health check")
    print("    GET  /model-info     - Model metadata\n")
    app.run(host="127.0.0.1", port=5000, debug=True)
