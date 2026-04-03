"""
=============================================================================
  FAKE NEWS DETECTION - FLASK REST API
  app.py
=============================================================================
  Serves the frontend and exposes a /predict endpoint.
  The model must be trained first by running: python train_model.py

  Usage:
      python app.py

  Endpoints:
      GET  /             → Serves the HTML frontend
      POST /predict      → Predicts FAKE or REAL for provided news text
      GET  /history      → Returns stored prediction history
      DELETE /history    → Clears prediction history
      GET  /model-info   → Returns model metadata (accuracy etc.)
=============================================================================
"""

import os
import json
import time
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

# ─────────────────────────────────────────────
#  APP SETUP
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow cross-origin requests for local dev

# ─────────────────────────────────────────────
#  FILE PATHS
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METADATA_PATH   = os.path.join(BASE_DIR, "model_metadata.json")
HISTORY_PATH    = os.path.join(BASE_DIR, "history.json")

# ─────────────────────────────────────────────
#  LOAD MODEL (once at startup)
# ─────────────────────────────────────────────
model      = None
vectorizer = None
metadata   = {}

def load_model():
    """Load the trained model and vectorizer from disk."""
    global model, vectorizer, metadata

    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("[WARNING] Model files not found. Run 'python train_model.py' first.")
        return False

    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)

    print(f"[INFO] Model loaded: {metadata.get('model_name', 'Unknown')}")
    print(f"[INFO] Model accuracy: {metadata.get('accuracy', 'N/A')}%")
    return True


# ─────────────────────────────────────────────
#  HISTORY HELPERS
# ─────────────────────────────────────────────
def load_history():
    """Load prediction history from JSON file."""
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, "r") as f:
            return json.load(f)
    return []


def save_history(history):
    """Persist prediction history to JSON file."""
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


# ─────────────────────────────────────────────
#  PREDICTION HELPER
# ─────────────────────────────────────────────
def predict_text(text: str):
    """
    Run TF-IDF + model inference on the given text.

    Returns:
        dict with keys: label, confidence, probabilities, word_count, char_count
    """
    if model is None or vectorizer is None:
        raise RuntimeError("Model not loaded. Run 'python train_model.py' first.")

    # Transform text
    X = vectorizer.transform([text])

    # Predict label
    prediction = model.predict(X)[0]
    label = "FAKE" if prediction == 1 else "REAL"

    # --------------------------------------------------
    # Confidence / probability scores
    # --------------------------------------------------
    if hasattr(model, "predict_proba"):
        # LogisticRegression has native probability
        proba = model.predict_proba(X)[0]
        real_prob = float(proba[0]) * 100
        fake_prob = float(proba[1]) * 100
    elif hasattr(model, "decision_function"):
        # PassiveAggressiveClassifier → sigmoid of decision score
        decision = float(model.decision_function(X)[0])
        # Map decision score to [0, 1] via sigmoid
        sig = 1 / (1 + np.exp(-decision))
        if prediction == 1:   # FAKE
            fake_prob = sig * 100
            real_prob = (1 - sig) * 100
        else:                 # REAL
            real_prob = sig * 100
            fake_prob = (1 - sig) * 100
    else:
        fake_prob = 90.0 if label == "FAKE" else 10.0
        real_prob = 100.0 - fake_prob

    # Clamp
    fake_prob = max(0.0, min(100.0, fake_prob))
    real_prob = max(0.0, min(100.0, real_prob))
    confidence = fake_prob if label == "FAKE" else real_prob

    return {
        "label":       label,
        "confidence":  round(confidence, 2),
        "probabilities": {
            "FAKE": round(fake_prob, 2),
            "REAL": round(real_prob, 2),
        },
        "word_count":  len(text.split()),
        "char_count":  len(text),
    }


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main frontend page."""
    return render_template("index.html", model_info=metadata)


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body (JSON):  { "text": "..." }
    Body (form):  text=...
    Returns JSON: { success, label, confidence, probabilities, ... }
    """
    # Accept both JSON and form data
    if request.is_json:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
    else:
        text = request.form.get("text", "").strip()

    # Validation
    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400

    if len(text) < 20:
        return jsonify({
            "success": False,
            "error": "Please enter at least 20 characters for a meaningful prediction."
        }), 400

    if len(text) > 100_000:
        return jsonify({"success": False, "error": "Text too long (max 100,000 chars)."}), 400

    # Run prediction
    try:
        start  = time.time()
        result = predict_text(text)
        elapsed = round((time.time() - start) * 1000, 1)  # ms
    except RuntimeError as e:
        return jsonify({"success": False, "error": str(e)}), 503
    except Exception as e:
        return jsonify({"success": False, "error": f"Prediction error: {str(e)}"}), 500

    # Build response payload
    response = {
        "success":       True,
        "label":         result["label"],
        "confidence":    result["confidence"],
        "probabilities": result["probabilities"],
        "word_count":    result["word_count"],
        "char_count":    result["char_count"],
        "elapsed_ms":    elapsed,
        "model_accuracy": metadata.get("accuracy", "N/A"),
        "model_name":     metadata.get("model_name", "Unknown"),
    }

    # Persist to history (keep last 100 entries)
    history = load_history()
    history.insert(0, {
        "text_preview":  text[:200] + ("..." if len(text) > 200 else ""),
        "label":         result["label"],
        "confidence":    result["confidence"],
        "word_count":    result["word_count"],
        "timestamp":     time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    history = history[:100]
    save_history(history)

    return jsonify(response), 200


@app.route("/history", methods=["GET"])
def get_history():
    """GET /history – Return stored prediction history."""
    history = load_history()
    return jsonify({"success": True, "history": history}), 200


@app.route("/history", methods=["DELETE"])
def clear_history():
    """DELETE /history – Wipe all stored history."""
    save_history([])
    return jsonify({"success": True, "message": "History cleared."}), 200


@app.route("/model-info", methods=["GET"])
def model_info():
    """GET /model-info – Return metadata about the loaded model."""
    if not metadata:
        return jsonify({"success": False, "error": "Model not loaded."}), 503
    return jsonify({"success": True, **metadata}), 200


# Serve static files from /static
@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(os.path.join(BASE_DIR, "static"), filename)


# ─────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  FAKE NEWS DETECTOR – FLASK SERVER")
    print("=" * 60)

    loaded = load_model()
    if not loaded:
        print("[WARNING] Starting server without model. Train first with:")
        print("          python train_model.py\n")

    print(f"[INFO] Server starting on http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
