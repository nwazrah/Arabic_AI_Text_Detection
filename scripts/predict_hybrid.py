"""
Run the hybrid (character n-gram + Farasa linguistic features) XGBoost model
on a piece of Arabic text. This is the best-performing model from the report
(93.16% internal accuracy).

Usage:
    python scripts/predict_hybrid.py "النص العربي هنا"
"""

import sys

import joblib
import numpy as np

from linguistic_features import FEATURE_ORDER, extract_linguistic_features

MODEL_DIR = "models/hybrid_xgboost_model"
LABELS = {0: "Human-written", 1: "AI-generated"}


def load_model(model_dir: str = MODEL_DIR):
    model = joblib.load(f"{model_dir}/hybrid_xgb.pkl")
    vectorizer = joblib.load(f"{model_dir}/tfidf_vectorizer.pkl")
    feature_columns = joblib.load(f"{model_dir}/linguistic_feature_columns.pkl")
    return model, vectorizer, feature_columns


def predict(text: str, model, vectorizer, feature_columns) -> tuple[str, float]:
    tfidf_vector = vectorizer.transform([text]).toarray()

    ling_features = extract_linguistic_features(text)
    ling_vector = np.array([[ling_features[name] for name in feature_columns]])

    x = np.hstack([tfidf_vector, ling_vector])
    proba = model.predict_proba(x)[0]
    pred_id = int(proba.argmax())
    return LABELS[pred_id], float(proba[pred_id])


if __name__ == "__main__":
    input_text = sys.argv[1] if len(sys.argv) > 1 else "هذا نص تجريبي لاختبار النموذج."
    mdl, vec, cols = load_model()
    assert cols == FEATURE_ORDER, "linguistic_feature_columns.pkl order does not match expected order"
    label, confidence = predict(input_text, mdl, vec, cols)
    print(f"{label} (confidence: {confidence:.3f})")
