# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
"""
=============================================================================
  FAKE NEWS DETECTION - MODEL TRAINING SCRIPT
  train_model.py
=============================================================================
  Trains a PassiveAggressiveClassifier on Fake.csv and True.csv datasets
  using TF-IDF vectorization. Saves the model and vectorizer to disk.

  Usage:
      python train_model.py

  Requirements:
      pip install pandas scikit-learn joblib
=============================================================================
"""

import os
import json
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import joblib
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
DATA_DIR      = "data"
FAKE_CSV      = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV      = os.path.join(DATA_DIR, "True.csv")
MODEL_PATH    = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
METADATA_PATH = "model_metadata.json"

# TF-IDF Parameters
MAX_FEATURES  = 50_000   # Maximum vocabulary size
NGRAM_RANGE   = (1, 2)   # Unigrams + bigrams
MAX_DF        = 0.95     # Ignore very common terms
MIN_DF        = 2        # Ignore very rare terms

# Training Parameters
TEST_SIZE     = 0.20     # 80/20 train-test split
RANDOM_STATE  = 42
MAX_ITER      = 50       # For PAC


def load_datasets():
    """
    Load Fake.csv and True.csv, assign labels, and combine into one DataFrame.
    Expected columns: title, text, subject, date  (standard Kaggle format)
    """
    print("=" * 60)
    print("  FAKE NEWS DETECTION - MODEL TRAINER")
    print("=" * 60)
    print("\n[1/5] Loading datasets...")

    if not os.path.exists(FAKE_CSV):
        raise FileNotFoundError(
            f"'{FAKE_CSV}' not found.\n"
            "Please download the dataset from Kaggle:\n"
            "  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
            "and place Fake.csv and True.csv inside the 'data/' folder."
        )
    if not os.path.exists(TRUE_CSV):
        raise FileNotFoundError(f"'{TRUE_CSV}' not found.")

    # Load CSVs
    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    print(f"   [OK] Fake news samples : {len(fake_df):,}")
    print(f"   [OK] Real news samples : {len(true_df):,}")

    # Assign labels: 0 = REAL, 1 = FAKE
    fake_df["label"] = 1
    true_df["label"] = 0

    # Combine
    df = pd.concat([fake_df, true_df], ignore_index=True)
    return df


def preprocess(df):
    """
    Preprocess the DataFrame:
      - Combine 'title' and 'text' columns for richer features
      - Drop NaN rows
      - Shuffle the dataset
    """
    print("\n[2/5] Preprocessing data...")

    # Merge title + text if both columns exist
    if "title" in df.columns and "text" in df.columns:
        df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    elif "text" in df.columns:
        df["content"] = df["text"].fillna("")
    else:
        # Fallback: use the first string column
        str_cols = [c for c in df.columns if df[c].dtype == object and c != "label"]
        df["content"] = df[str_cols[0]].fillna("") if str_cols else ""

    # Remove rows with empty content
    df = df[df["content"].str.strip().str.len() > 20].copy()
    df = df.dropna(subset=["content", "label"])

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"   [OK] Total samples after preprocessing : {len(df):,}")
    print(f"   [OK] Fake samples : {df['label'].sum():,}")
    print(f"   [OK] Real samples : {(df['label'] == 0).sum():,}")
    return df


def vectorize(X_train, X_test):
    """
    Fit a TF-IDF vectorizer on the training set and transform both sets.
    """
    print("\n[3/5] Vectorizing text with TF-IDF...")

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        max_df=MAX_DF,
        min_df=MIN_DF,
        sublinear_tf=True,       # Apply log(1+tf) scaling
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\b[a-zA-Z][a-zA-Z0-9]{2,}\b",  # Min 3-char tokens
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    print(f"   [OK] Vocabulary size : {len(vectorizer.vocabulary_):,} features")
    print(f"   [OK] Train matrix    : {X_train_tfidf.shape}")
    print(f"   [OK] Test matrix     : {X_test_tfidf.shape}")

    return vectorizer, X_train_tfidf, X_test_tfidf


def train_and_evaluate(X_train, y_train, X_test, y_test):
    """
    Train both a PassiveAggressiveClassifier and LogisticRegression,
    then pick the better-performing model.
    """
    print("\n[4/5] Training models...")

    models = {
        "PassiveAggressiveClassifier": PassiveAggressiveClassifier(
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            C=1.0,
            tol=1e-3,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            C=5.0,
            solver="lbfgs",
            n_jobs=-1,
        ),
    }

    best_model_name = None
    best_model      = None
    best_accuracy   = 0.0
    results         = {}

    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        y_pred   = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        results[name] = {
            "accuracy": accuracy,
            "report":   classification_report(y_test, y_pred, target_names=["REAL", "FAKE"]),
            "cm":       confusion_matrix(y_test, y_pred).tolist(),
            "time":     round(elapsed, 2),
        }

        print(f"\n   -- {name} --")
        print(f"      Accuracy   : {accuracy * 100:.2f}%")
        print(f"      Train time : {elapsed:.2f}s")

        if accuracy > best_accuracy:
            best_accuracy   = accuracy
            best_model      = model
            best_model_name = name

    print(f"\n   [BEST] Model : {best_model_name} ({best_accuracy * 100:.2f}%)")

    # Print detailed report for best model
    print("\n   Classification Report (Best Model):")
    print(results[best_model_name]["report"])

    return best_model, best_model_name, best_accuracy, results


def save_artifacts(vectorizer, model, model_name, accuracy, results):
    """
    Persist the vectorizer and model to disk using joblib.
    Also save metadata as JSON for the Flask API to read.
    """
    print("\n[5/5] Saving model artifacts...")

    joblib.dump(vectorizer, VECTORIZER_PATH, compress=3)
    joblib.dump(model, MODEL_PATH, compress=3)

    print(f"   [SAVED] Vectorizer -> {VECTORIZER_PATH}")
    print(f"   [SAVED] Model      -> {MODEL_PATH}")

    # Save metadata
    metadata = {
        "model_name":  model_name,
        "accuracy":    round(accuracy * 100, 2),
        "max_features": MAX_FEATURES,
        "ngram_range": list(NGRAM_RANGE),
        "all_results": {
            k: {"accuracy": round(v["accuracy"] * 100, 2), "time": v["time"]}
            for k, v in results.items()
        },
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"   [SAVED] Metadata   -> {METADATA_PATH}")
    print("\n" + "=" * 60)
    print(f"  TRAINING COMPLETE! Model accuracy: {accuracy * 100:.2f}%")
    print("  Run: python app.py  to start the web server.")
    print("=" * 60 + "\n")


def main():
    """Main training pipeline."""
    # 1. Load data
    df = load_datasets()

    # 2. Preprocess
    df = preprocess(df)

    # 3. Split
    X = df["content"].values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 4. TF-IDF
    vectorizer, X_train_tfidf, X_test_tfidf = vectorize(X_train, X_test)

    # 5. Train
    model, model_name, accuracy, results = train_and_evaluate(
        X_train_tfidf, y_train, X_test_tfidf, y_test
    )

    # 6. Save
    save_artifacts(vectorizer, model, model_name, accuracy, results)


if __name__ == "__main__":
    main()
