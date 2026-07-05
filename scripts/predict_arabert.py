"""
Run the fine-tuned AraBERTv2 transformer model on a piece of Arabic text.

Usage:
    python scripts/predict_arabert.py "النص العربي هنا"
"""

import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "models/arabert_model"
LABELS = {0: "Human-written", 1: "AI-generated"}


def load_model(model_dir: str = MODEL_DIR):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def predict(text: str, tokenizer, model) -> tuple[str, float]:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256)
    with torch.no_grad():
        logits = model(**encoded).logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred_id = int(probs.argmax())
    return LABELS[pred_id], float(probs[pred_id])


if __name__ == "__main__":
    input_text = sys.argv[1] if len(sys.argv) > 1 else "هذا نص تجريبي لاختبار النموذج."
    tok, mdl = load_model()
    label, confidence = predict(input_text, tok, mdl)
    print(f"{label} (confidence: {confidence:.3f})")
