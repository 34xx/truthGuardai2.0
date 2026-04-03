import os
import json
import time
import joblib
import numpy as np
import streamlit as st

# ─────────────────────────────────────────────
#  FILE PATHS
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METADATA_PATH   = os.path.join(BASE_DIR, "model_metadata.json")

# ─────────────────────────────────────────────
#  APP CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TruthGuard AI - Fake News Detector",
    page_icon="🛡️",
    layout="centered"
)

# ─────────────────────────────────────────────
#  LOAD MODEL AND VECTORIZER
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_and_metadata():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None, {}

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    
    metadata = {}
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)
            
    return model, vectorizer, metadata

model, vectorizer, metadata = load_model_and_metadata()

# ─────────────────────────────────────────────
#  PREDICTION LOGIC
# ─────────────────────────────────────────────
def predict_text(text: str):
    if model is None or vectorizer is None:
        raise RuntimeError("Model not loaded. Run 'train_model.py' first.")

    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    label = "FAKE" if prediction == 1 else "REAL"

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        real_prob = float(proba[0]) * 100
        fake_prob = float(proba[1]) * 100
    elif hasattr(model, "decision_function"):
        decision = float(model.decision_function(X)[0])
        sig = 1 / (1 + np.exp(-decision))
        if prediction == 1:
            fake_prob = sig * 100
            real_prob = (1 - sig) * 100
        else:
            real_prob = sig * 100
            fake_prob = (1 - sig) * 100
    else:
        fake_prob = 90.0 if label == "FAKE" else 10.0
        real_prob = 100.0 - fake_prob

    fake_prob = max(0.0, min(100.0, fake_prob))
    real_prob = max(0.0, min(100.0, real_prob))
    confidence = fake_prob if label == "FAKE" else real_prob

    return {
        "label": label,
        "confidence": round(confidence, 2),
        "probabilities": {
            "FAKE": round(fake_prob, 2),
            "REAL": round(real_prob, 2),
        },
        "word_count": len(text.split()),
        "char_count": len(text),
    }

# ─────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────
st.title("🛡️ TruthGuard AI")
st.subheader("Detect Fake News Instantly")

if "history" not in st.session_state:
    st.session_state.history = []

if not model:
    st.error("Model files not found! Please run `python train_model.py` before starting the app to generate `model.pkl` and `vectorizer.pkl`.")
    st.stop()

st.sidebar.title("ℹ️ About the Model")
st.sidebar.info(f"**Model Name:** {metadata.get('model_name', 'Unknown')}\n\n**Accuracy:** {metadata.get('accuracy', 'N/A')}%")

st.markdown("Paste any news article, headline, or text below. The AI will analyze it and predict whether it is **REAL** or **FAKE** news.")

text_input = st.text_area("News Text", height=200, placeholder="Example: Scientists discover that drinking coffee causes sudden teleportation...")

if st.button("🔍 Check News"):
    if len(text_input) < 20:
        st.warning("Please enter at least 20 characters for a meaningful prediction.")
    elif len(text_input) > 100000:
        st.warning("Text too long (max 100,000 chars).")
    else:
        with st.spinner("Analyzing text..."):
            start_time = time.time()
            result = predict_text(text_input)
            elapsed_ms = round((time.time() - start_time) * 1000, 1)

            st.session_state.history.insert(0, {
                "text": text_input[:150] + "...",
                "label": result["label"],
                "confidence": result["confidence"],
                "time": time.strftime("%H:%M:%S")
            })

            if result["label"] == "FAKE":
                st.error("🚨 FAKE NEWS DETECTED")
            else:
                st.success("✅ REAL NEWS DETECTED")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Confidence", f"{result['confidence']}%")
            col2.metric("Prediction Time", f"{elapsed_ms} ms")
            col3.metric("Word Count", result['word_count'])
            col4.metric("Char Count", result['char_count'])

            st.markdown("### Probability Distribution")
            st.progress(int(result["probabilities"]["REAL"]), text=f"REAL: {result['probabilities']['REAL']}%")
            st.progress(int(result["probabilities"]["FAKE"]), text=f"FAKE: {result['probabilities']['FAKE']}%")

if st.session_state.history:
    st.markdown("---")
    st.subheader("🕓 Prediction History")
    for item in st.session_state.history[:10]:
        with st.expander(f"{item['label']} - {item['confidence']}% (At {item['time']})"):
            st.write(item['text'])

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()
