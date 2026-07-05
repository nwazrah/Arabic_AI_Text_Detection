"""
Farasa-based linguistic/stylometric feature extraction for the hybrid model.

This reproduces the 13 features described in Section 3.3.2 of the project
report (avg_word_len, POS ratios, TTR, sentence length, etc.). The original
training notebook that produced these exact features was not part of the
exported model artifacts, so this is a best-effort reconstruction based on
the report's written definitions and the feature names stored in
`linguistic_feature_columns.pkl`. If you retrain the model, verify this
still matches your own Farasa tagger output.

Requires a working Java runtime (Farasa is a Java toolkit wrapped by the
`farasapy` package, which downloads its jar file on first use).
"""

import os
import re

# Ensure the Farasa JVM subprocess reads/writes UTF-8 regardless of the host
# locale (some JDKs decouple stdout encoding from file.encoding on Windows).
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8")

from farasa.pos import FarasaPOSTagger

FEATURE_ORDER = [
    "NOUN_ratio",
    "VERB_ratio",
    "PART_ratio",
    "ADJ_ratio",
    "NUM_ratio",
    "PRON_ratio",
    "DET_ratio",
    "PUNC_ratio",
    "avg_word_len",
    "word_count",
    "TTR_ratio",
    "avg_sentence_len",
    "UNKNOWN_ratio",
]

_SENTENCE_SPLIT_RE = re.compile(r"[.!?؟]+")

_pos_tagger = None


def _get_tagger():
    global _pos_tagger
    if _pos_tagger is None:
        _pos_tagger = FarasaPOSTagger(interactive=True)
    return _pos_tagger


def _tag_category(tag: str) -> str:
    if tag.startswith("S") or tag in ("NOUN", "FOREIGN"):
        return "NOUN"
    if tag.startswith("V"):
        return "VERB"
    if tag in ("CONJ", "PREP", "PRON", "H") or tag.startswith("PART"):
        return "PART"
    if tag.startswith("ADJ"):
        return "ADJ"
    if tag.startswith("NUM") or tag.startswith("NSUFF"):
        return "NUM"
    if tag.startswith("PRON"):
        return "PRON"
    if tag.startswith("DET"):
        return "DET"
    if tag.startswith("PUNC"):
        return "PUNC"
    return "UNKNOWN"


def extract_linguistic_features(text: str) -> dict:
    """Return a dict of the 13 linguistic features for a single text sample."""
    text = (text or "").strip()
    if not text:
        return {name: 0.0 for name in FEATURE_ORDER}

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    sentence_lengths = [len(s.split()) for s in sentences] or [len(text.split())]
    avg_sentence_len = sum(sentence_lengths) / len(sentence_lengths)

    tagged = _get_tagger().tag(text)
    tokens = tagged.split()

    clean_words = []
    counts = {"NOUN": 0, "VERB": 0, "PART": 0, "ADJ": 0, "NUM": 0, "PRON": 0, "DET": 0, "PUNC": 0, "UNKNOWN": 0}

    for tok in tokens:
        if "/" not in tok:
            counts["UNKNOWN"] += 1
            continue
        word, tag = tok.rsplit("/", 1)
        clean_words.append(word)
        counts[_tag_category(tag)] += 1

    total_tokens = len(tokens) or 1
    word_count = len(clean_words)
    avg_word_len = (sum(len(w) for w in clean_words) / word_count) if word_count else 0.0
    ttr_ratio = (len(set(clean_words)) / word_count) if word_count else 0.0

    features = {
        "NOUN_ratio": counts["NOUN"] / total_tokens,
        "VERB_ratio": counts["VERB"] / total_tokens,
        "PART_ratio": counts["PART"] / total_tokens,
        "ADJ_ratio": counts["ADJ"] / total_tokens,
        "NUM_ratio": counts["NUM"] / total_tokens,
        "PRON_ratio": counts["PRON"] / total_tokens,
        "DET_ratio": counts["DET"] / total_tokens,
        "PUNC_ratio": counts["PUNC"] / total_tokens,
        "avg_word_len": avg_word_len,
        "word_count": word_count,
        "TTR_ratio": ttr_ratio,
        "avg_sentence_len": avg_sentence_len,
        "UNKNOWN_ratio": counts["UNKNOWN"] / total_tokens,
    }
    return features
