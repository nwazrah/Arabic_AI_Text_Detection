# Arabic AI Text Detection

Detecting AI-generated Arabic text using classical ML, linguistic features, and transformer fine-tuning.

**Try it live:** 🤗 [Hugging Face Space — arabic-ai-text-detector](https://huggingface.co/spaces/nawaf11570/arabic-ai-text-detector)

---

## Overview

This project investigates practical machine learning methods for distinguishing **human-written** from **AI-generated Arabic text**. Arabic is a difficult target for this task: rich morphology, inconsistent punctuation conventions, and huge stylistic variation between Modern Standard Arabic (MSA) and dialectal/informal writing make many English-centric detection techniques unreliable.

Five modeling approaches were built and compared — a Naive Bayes baseline, a character n-gram classifier, a Farasa linguistic-feature + XGBoost classifier, a fine-tuned AraBERTv2 transformer, and a **hybrid model** combining character n-grams with linguistic features. The hybrid model achieved the best result, **93.16% internal accuracy**, and generalized well to text from language models never seen during training (86% external accuracy).

This repository publishes the two strongest, ready-to-use models from that work, the training dataset, and the full project report.

## Problem Statement

Large language models can now produce fluent Arabic text that is difficult to distinguish from human writing, which raises concerns for authorship attribution, academic integrity, and the reliability of online Arabic content. Most existing AI-text detection research targets English; Arabic remains comparatively underexplored due to the lack of large, realistic benchmarks and the language's morphological complexity. This project asks a practical question: **can lightweight, partly-interpretable models reliably separate human from AI-generated Arabic text, without depending solely on deep transformer architectures?**

## Dataset

The published dataset, [`dataset/merged_dataset_clean2.csv`](dataset/merged_dataset_clean2.csv), contains **7,945 human-collected Arabic text samples**, each paired with one or more AI-rephrased versions of the same text produced by different language models. Rephrasing (rather than open-ended topic generation) was used deliberately: early experiments showed that asking an LLM to write about a topic from scratch produced unnaturally formal text that made the detection task artificially easy. Rephrasing real human text at a sampling temperature of 1.0 keeps topic and content constant while only the *style* changes, which is a much more realistic and challenging test of detection.

| Column | Description |
|---|---|
| `human_collected_dataset` | Original human-written Arabic text, scraped from news platforms and user comments (social media / YouTube). |
| `gemini_rephrased_v2_5` | The same text rephrased by Gemini. This is the AI-generation source retained in the final balanced training set used in the report, after manual filtering for coherence and naturalness. |
| `rephrased_v_llm` | Rephrased version from an additional LLM, explored during dataset construction. |
| `rewritten` | Rephrased version from another rewriting pass, explored during dataset construction. |

After filtering and balancing (keeping only high-quality Gemini rephrasings, one AI sample per human sample), the report's final experiments used **12,796 balanced samples** (70% / 20% / 10% train / validation / test split, class-balanced in every split).

### Sample preview

| human_collected_dataset | gemini_rephrased_v2_5 |
|---|---|
| نسيت من malwarebytes 🙂 والله لي من صورت افكر اقول في شي انا نسيته .. حسبي الله لكن بسيطة النتيجة هي وحدة. | نسيت برنامج Malwarebytes 🙂! والله من زمان أفكر في شيء نسيته.. حسبي الله. لكن النتيجة بسيطة، وهي وحدة. |
| من فترة تطبيق avast اتوقع الي تحميك من الفيروسات حذف كل الملفات بالبي سي حقي حتى ملفات داخل النظام و اضطريت افرمت ام البي سي و حلفت بعدها ما احمل anti virus بعدها | من زمان تطبيق Avast، اللي يحميك من الفيروسات، حذف كل الملفات من جهازي، حتى ملفات النظام. واضطريت أفرمت الجهاز، ومن بعدها حلفت ما أحمل برنامج حماية مرة ثانية. |

Notice how the human sample keeps informal spacing, English brand names, and loose punctuation, while the AI-rephrased version cleans up punctuation and regularizes sentence structure — exactly the kind of stylistic asymmetry the models below learn to detect.

## Models Included

| Folder | Model | Internal Accuracy | Notes |
|---|---|---|---|
| [`models/hybrid_xgboost_model/`](models/hybrid_xgboost_model) | **Hybrid**: character n-grams (TF‑IDF) + Farasa linguistic features → XGBoost | **93.16%** (best) | Best overall performer; partially interpretable via linguistic feature importances. Requires Farasa (Java) at inference time. |
| [`models/arabert_model/`](models/arabert_model) | Fine-tuned **AraBERTv2** (`aubmindlab/bert-base-arabertv02`), binary sequence classification | 85.23% | Pure transformer/semantic model; no extra NLP tooling needed beyond `transformers`. |

Both models output two classes: `0 = Human-written`, `1 = AI-generated`. Both are also mirrored on the Hugging Face Hub: [arabic-ai-arabert](https://huggingface.co/nawaf11570/arabic-ai-arabert) · [arabic-ai-hybrid-xgboost](https://huggingface.co/nawaf11570/arabic-ai-hybrid-xgboost).

> Three other models from the report (Naive Bayes, standalone character n-gram/LogReg, standalone Farasa + XGBoost) are discussed for comparison in the [report](report/Arabic_AI_Text_Detection_Report.pdf) but are not published here, since the two models above supersede them in accuracy.

## How to Run Each Model

### Setup

```bash
git clone https://github.com/nwazrah/Arabic_AI_Text_Detection.git
cd Arabic_AI_Text_Detection
pip install -r requirements.txt
```

The AraBERT model's weight file is stored with **Git LFS**. If `models/arabert_model/model.safetensors` looks like a small text pointer file after cloning, install [Git LFS](https://git-lfs.com/) and run `git lfs pull`.

The hybrid model additionally needs a **Java runtime** installed (Farasa is a Java-based Arabic NLP toolkit, wrapped here by the `farasapy` Python package, which downloads its model jar automatically on first use).

### AraBERT model

```bash
python scripts/predict_arabert.py "هذا نص تجريبي لاختبار النموذج."
```

Or in Python:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("models/arabert_model")
model = AutoModelForSequenceClassification.from_pretrained("models/arabert_model")

inputs = tokenizer("النص العربي هنا", return_tensors="pt", truncation=True, max_length=256)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]

print("AI-generated" if probs.argmax() == 1 else "Human-written", float(probs.max()))
```

### Hybrid XGBoost model

```bash
python scripts/predict_hybrid.py "هذا نص تجريبي لاختبار النموذج."
```

This script (see [`scripts/predict_hybrid.py`](scripts/predict_hybrid.py) and [`scripts/linguistic_features.py`](scripts/linguistic_features.py)) vectorizes the text with the saved TF‑IDF character n-gram vectorizer, computes the 13 Farasa-based linguistic features described in the report, concatenates both feature blocks, and calls `hybrid_xgb.pkl`'s `predict_proba`.

> **Note on the linguistic feature extractor:** the original notebook that produced the exact Farasa feature-extraction code used during training was not part of the exported model artifacts. `scripts/linguistic_features.py` is a careful reconstruction based on the feature definitions written out in Section 3.3.2 of the report and the column names stored in `linguistic_feature_columns.pkl`. It reproduces the report's methodology faithfully, but if you retrain or fine-tune this model, double-check it against your own Farasa tagger output first.

## Results / Evaluation Summary

Full methodology, error analysis, and feature-importance discussion are in [`report/Arabic_AI_Text_Detection_Report.pdf`](report/Arabic_AI_Text_Detection_Report.pdf). Key results:

### Internal evaluation (held-out test set)

| Model | Human P/R/F1 | AI P/R/F1 | Accuracy | Support |
|---|---|---|---|---|
| Naive Bayes | 0.57 / 0.44 / 0.49 | 0.55 / 0.67 / 0.61 | 55.66% | 2560 |
| Char N-grams (LogReg) | 0.87 / 0.86 / 0.87 | 0.87 / 0.87 / 0.87 | 86.99% | 2560 |
| Farasa + XGBoost | 0.85 / 0.80 / 0.82 | 0.77 / 0.83 / 0.80 | 81.18% | 2875 |
| **AraBERTv2 (fine-tuned)** | 0.86 / 0.85 / 0.85 | 0.85 / 0.86 / 0.85 | **85.23%** | 1517 |
| **Hybrid (N-grams + Linguistic)** | 0.94 / 0.92 / 0.93 | 0.92 / 0.94 / 0.93 | **93.16%** | 2560 |

### External evaluation (unseen human text + unseen LLM outputs)

Only the hybrid model was evaluated on a fully external test set — fresh human text from new sources plus AI text from LLMs not seen during training:

| Model | Human P/R/F1 | AI P/R/F1 | Accuracy | Support |
|---|---|---|---|---|
| Hybrid (external test) | 0.91 / 0.80 / 0.85 | 0.82 / 0.93 / 0.87 | 86.0% | 348 |

### Confusion matrix — hybrid model, internal test set

| | Predicted Human | Predicted AI |
|---|---|---|
| **Actual Human** | 1163 | 102 |
| **Actual AI** | 73 | 1222 |

Most errors come from misclassifying human text as AI, not the reverse.

### What signals matter most

Feature-importance analysis of the hybrid model's XGBoost component found `avg_word_len`, `PUNC_ratio`, `PART_ratio`, and `NOUN_ratio` to be the strongest linguistic indicators. Broadly, AI-generated Arabic tends toward more consistent punctuation, longer average word length, and more determiners/adjectives, while human writing shows more dialectal fragments, informal spacing, and misspellings (see Section 4.4 of the report for the full breakdown, including the strongest character n-gram indicators).

## Project Structure

```
Arabic_AI_Text_Detection/
├── README.md
├── requirements.txt
├── dataset/
│   └── merged_dataset_clean2.csv       # 7,945 human + AI-rephrased text pairs
├── models/
│   ├── arabert_model/                  # Fine-tuned AraBERTv2 transformer
│   │   ├── config.json
│   │   ├── model.safetensors           # tracked with Git LFS
│   │   ├── tokenizer.json
│   │   ├── tokenizer_config.json
│   │   ├── special_tokens_map.json
│   │   └── vocab.txt
│   └── hybrid_xgboost_model/           # Best-performing hybrid model
│       ├── hybrid_xgb.pkl
│       ├── tfidf_vectorizer.pkl
│       └── linguistic_feature_columns.pkl
├── report/
│   └── Arabic_AI_Text_Detection_Report.pdf
└── scripts/
    ├── predict_arabert.py
    ├── predict_hybrid.py
    └── linguistic_features.py
```

## Requirements / Install

- Python 3.9+
- See [`requirements.txt`](requirements.txt): `transformers`, `torch`, `scikit-learn`, `xgboost`, `joblib`, `farasapy`, `numpy`, `pandas`
- A Java runtime (JRE 8+) for the hybrid model's Farasa dependency
- [Git LFS](https://git-lfs.com/) to pull `model.safetensors`

```bash
pip install -r requirements.txt
```

## Hugging Face Demo

An interactive demo is available on Hugging Face Spaces, where you can test both models (or compare them side by side) on your own Arabic text:

**🤗 [huggingface.co/spaces/nawaf11570/arabic-ai-text-detector](https://huggingface.co/spaces/nawaf11570/arabic-ai-text-detector)**

Companion model repos used by the Space: [arabic-ai-arabert](https://huggingface.co/nawaf11570/arabic-ai-arabert) · [arabic-ai-hybrid-xgboost](https://huggingface.co/nawaf11570/arabic-ai-hybrid-xgboost)

> **Note:** the Space sleeps after a period of inactivity. On the first request after waking up, the hybrid model needs to download Farasa's ~240 MB POS-tagger jar, which can take a few minutes; subsequent requests are fast. The AraBERT model has no such delay.

## Notes for Future Users

- **Model provenance:** `arabert_model` is a fine-tuned checkpoint of [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02). `hybrid_xgboost_model` combines a character-level (2–5 gram) TF‑IDF vectorizer (20,000 features) with 13 Farasa-derived linguistic features, fed into an `XGBClassifier`.
- **Feature order matters:** the hybrid model expects a 20,013-dimension input vector — the 20,000 TF‑IDF features first, followed by the 13 linguistic features in the exact order stored in `linguistic_feature_columns.pkl`. `scripts/predict_hybrid.py` handles this for you.
- **Dataset scope:** the dataset is balanced and sufficient to validate the report's conclusions, but is limited in genre and dialect coverage relative to the full diversity of Arabic writing. Treat it as a solid starting point, not an exhaustive benchmark.
- **Model longevity:** detection accuracy will likely degrade as newer language models change their stylistic fingerprints. Both models here reflect the generation of LLMs available at the time of writing (late 2025); periodic re-evaluation against new AI text sources is recommended.
- **Git LFS quota:** `model.safetensors` (~540 MB) is tracked with Git LFS. GitHub's free tier includes 1 GB of LFS storage and 1 GB/month of LFS bandwidth — a handful of clones can exhaust the free bandwidth quota. If that happens, prefer downloading the model from the Hugging Face Space/model repo instead of cloning this GitHub repo repeatedly.
- **Authors:** Rashid Binkulaib, Mohammed Alomar, Nawaf Alwazrah — CSC361: Artificial Intelligence, December 2025 (Instructor: Dr. Hassan Mathkour).
