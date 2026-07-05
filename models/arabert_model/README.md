---
language: ar
license: apache-2.0
base_model: aubmindlab/bert-base-arabertv02
tags:
  - text-classification
  - arabic
  - ai-text-detection
  - arabert
pipeline_tag: text-classification
---

# Arabic AI Text Detector — AraBERTv2 (fine-tuned)

Fine-tuned [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02) for binary classification of Arabic text as **human-written** or **AI-generated**.

- `LABEL_0` = Human-written
- `LABEL_1` = AI-generated

Trained on a balanced set of human-collected Arabic text (news articles, social media/YouTube comments) paired with Gemini-rephrased AI versions of the same text. Achieves **85.23% accuracy** on the held-out internal test set.

Part of the [Arabic AI Text Detection](https://github.com/nwazrah/Arabic_AI_Text_Detection) project (CSC361, December 2025). See the full [project report](https://github.com/nwazrah/Arabic_AI_Text_Detection/blob/main/report/Arabic_AI_Text_Detection_Report.pdf) and the companion [hybrid model](https://huggingface.co/nawaf11570/arabic-ai-hybrid-xgboost), which performs even better (93.16%).

Try both models interactively: [🤗 Space](https://huggingface.co/spaces/nawaf11570/arabic-ai-text-detector)

## Usage

```python
from transformers import pipeline

clf = pipeline("text-classification", model="nawaf11570/arabic-ai-arabert")
clf("هذا نص تجريبي لاختبار النموذج.")
```
