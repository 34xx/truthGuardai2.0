# 🛡️ TruthGuard AI — Fake News Detector

A full-stack AI-powered fake news detection system using **Machine Learning** (PassiveAggressiveClassifier) + **NLP** (TF-IDF Vectorization) and a modern dark-mode Flask web interface.

---

## 📁 Project Structure

```
fake-news-detector/
│
├── train_model.py          ← ML training pipeline
├── app.py                  ← Flask REST API server
├── model.pkl               ← Saved trained model (after training)
├── vectorizer.pkl          ← Saved TF-IDF vectorizer (after training)
├── model_metadata.json     ← Accuracy + model info (after training)
├── history.json            ← Auto-created prediction history
├── requirements.txt        ← Python dependencies
│
├── templates/
│   └── index.html          ← Frontend UI
│
├── static/
│   ├── style.css           ← Premium dark/light mode CSS
│   └── script.js           ← All client-side JS logic
│
└── data/
    ├── Fake.csv            ← FAKE news dataset (you need to download)
    └── True.csv            ← REAL news dataset (you need to download)
```

---

## ⚙️ Step-by-Step Setup Guide

### Step 1 — Prerequisites

Make sure you have **Python 3.9+** installed:

```bash
python --version
```

### Step 2 — Install Dependencies

Navigate to the project directory:

```bash
cd fake-news-detector
```

Install all Python packages:

```bash
pip install -r requirements.txt
```

### Step 3 — Download the Dataset

1. Go to Kaggle: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Download and extract the ZIP.
3. Copy **`Fake.csv`** and **`True.csv`** into the `data/` folder.

> The CSVs should have columns: `title`, `text`, `subject`, `date`

### Step 4 — Train the Model

```bash
python train_model.py
```

This will:
- Load and preprocess both CSVs
- Apply TF-IDF vectorization (50,000 features, 1-2 grams)
- Train both **PassiveAggressiveClassifier** and **LogisticRegression**
- Automatically pick the better model
- Save `model.pkl` and `vectorizer.pkl`
- Print a detailed classification report

Expected output:
```
──────────────────────────────────────────────────
  FAKE NEWS DETECTION - MODEL TRAINER
──────────────────────────────────────────────────
[1/5] Loading datasets...
   ✓ Fake news samples : 23,481
   ✓ Real news samples : 21,417
...
  TRAINING COMPLETE! Model accuracy: 99.xx%
```

### Step 5 — Start the Web Server

```bash
python app.py
```

You should see:
```
[INFO] Model loaded: PassiveAggressiveClassifier
[INFO] Model accuracy: 99.48%
[INFO] Server starting on http://127.0.0.1:5000
```

### Step 6 — Open in Browser

Navigate to: **http://127.0.0.1:5000**

---

## 🖥️ Features

| Feature | Description |
|---|---|
| ✏️ Text Input | Paste any news article text |
| 📄 File Upload | Upload `.txt` / `.md` files |
| 📊 Probability Chart | Visual bar chart of FAKE vs REAL probabilities |
| 🕓 Prediction History | Last 100 predictions stored & displayed |
| 🌙 Dark/Light Mode | Toggle with memory (localStorage) |
| ⚡ Loading Animation | Animated spinner with progress stages |
| 🔢 Confidence Score | Exact % confidence from ML model |
| 📈 Model Accuracy | Displayed live in header badge |
| ⌨️ Keyboard Shortcut | `Ctrl+Enter` or `Cmd+Enter` to submit |
| 📱 Responsive | Works on mobile & desktop |

---

## 🔌 REST API Reference

### `POST /predict`

Accepts JSON body:
```json
{ "text": "Your news article text here..." }
```

Returns:
```json
{
  "success": true,
  "label": "FAKE",
  "confidence": 97.34,
  "probabilities": {
    "FAKE": 97.34,
    "REAL": 2.66
  },
  "word_count": 142,
  "char_count": 874,
  "elapsed_ms": 12.5,
  "model_accuracy": 99.48,
  "model_name": "PassiveAggressiveClassifier"
}
```

### `GET /history`

Returns the last 100 stored predictions.

### `DELETE /history`

Clears the entire prediction history.

### `GET /model-info`

Returns metadata about the currently loaded model.

---

## 🧠 How It Works

```
News Text
    │
    ▼
TF-IDF Vectorizer  (50,000 features, bigrams)
    │
    ▼
PassiveAggressiveClassifier / LogisticRegression
    │
    ▼
Label: FAKE / REAL  +  Confidence Score
```

1. **TF-IDF Vectorization**: Converts text into a sparse numerical matrix representing term frequency-inverse document frequency. This captures word importance across documents.
2. **Passive Aggressive Classifier**: An online learning algorithm ideal for large text datasets. It aggressively updates weights when it makes mistakes, passively stays the same when correct.
3. **Logistic Regression**: A probabilistic classifier that gives native `.predict_proba()` scores, useful for smooth confidence values.
4. The system picks whichever model performs better on the test set.

---

## 🛠️ Troubleshooting

| Issue | Solution |
|---|---|
| `Model files not found` | Run `python train_model.py` first |
| `Fake.csv not found` | Download datasets from Kaggle and place in `data/` |
| Port 5000 already in use | Change port in `app.py`: `app.run(port=5001)` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Confidence always shows ~50% | Normal for borderline articles; model is uncertain |

---

## 📦 Tech Stack

- **Backend**: Python 3.9+, Flask 3.0, scikit-learn 1.5
- **NLP**: TF-IDF Vectorizer (scikit-learn)
- **ML Models**: PassiveAggressiveClassifier, LogisticRegression
- **Serialization**: joblib
- **Frontend**: Vanilla HTML5, CSS3, JavaScript (ES6+)
- **Charts**: Chart.js 4.4

---

*For educational purposes only. Always verify news from multiple credible sources.*
