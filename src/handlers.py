"""UI and prediction handlers for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.cleaner import clean_text
from src.sentiment import compute_lexicon_score, score_to_label

DATA_PATH = Path("data/topic_results.csv")
SENTIMENT_METRICS_PATH = Path("outputs/sentiment_metrics.json")
TOPIC_SUMMARY_PATH = Path("outputs/topic_summary.json")
FIGURES_DIR = Path("outputs/figures")


def artifacts_ready() -> bool:
    """Return True if all pipeline output artifacts exist."""
    return (
        DATA_PATH.exists()
        and SENTIMENT_METRICS_PATH.exists()
        and TOPIC_SUMMARY_PATH.exists()
    )


def load_dashboard_data() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load processed dataset, sentiment metrics, and topic modeling summary."""
    df = pd.read_csv(DATA_PATH)
    sentiment_metrics = json.loads(SENTIMENT_METRICS_PATH.read_text(encoding="utf-8"))
    topic_summary = json.loads(TOPIC_SUMMARY_PATH.read_text(encoding="utf-8"))
    return df, sentiment_metrics, topic_summary


def filter_reviews(
    df: pd.DataFrame,
    categories: list[str],
    sentiments: list[str],
    search_query: str = "",
) -> pd.DataFrame:
    """Filter reviews by category, sentiment label, and optional title/text search."""
    filtered = df.copy()
    if categories:
        filtered = filtered[filtered["category"].isin(categories)]
    if sentiments:
        filtered = filtered[filtered["sentiment_label"].isin(sentiments)]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["title"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["review_text"].fillna("").str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]
    return filtered


def build_model_comparison_table(sentiment_metrics: dict[str, Any]) -> pd.DataFrame:
    """Format supervised sentiment model metrics into a clean comparison table."""
    rows = []
    best_model = sentiment_metrics.get("best_model", "")
    for name, metrics in sentiment_metrics.get("models", {}).items():
        rows.append(
            {
                "Model": name,
                "Accuracy": f"{metrics['accuracy']:.2%}",
                "Macro F1": f"{metrics['macro_f1']:.2%}",
                "Status": "Selected" if name == best_model else "Baseline",
            }
        )
    return pd.DataFrame(rows)


def build_topic_table(topic_summary: dict[str, Any], model_key: str) -> pd.DataFrame:
    """Build a structured summary table for LDA or LSA topics."""
    section = topic_summary.get(model_key, {})
    counts = section.get("topic_counts", {})
    rows = []
    for topic in section.get("topics", []):
        label = topic["label"]
        rows.append(
            {
                "Topic": f"Topic {topic['topic_id'] + 1}",
                "Top Keywords": ", ".join(topic["top_terms"]),
                "Documents": counts.get(label, 0),
            }
        )
    return pd.DataFrame(rows)


def train_sentiment_predictor(
    df: pd.DataFrame,
) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Fit TF-IDF + LogisticRegression classifier for live review prediction."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2)
    X = vectorizer.fit_transform(df["cleaned_text"].fillna(""))
    classifier = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    )
    classifier.fit(X, df["sentiment_label"])
    return vectorizer, classifier


def handle_live_prediction(
    text: str,
    vectorizer: TfidfVectorizer,
    classifier: LogisticRegression,
) -> dict[str, Any]:
    """Clean input text and return both ML and lexicon sentiment predictions."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    predicted_label = str(classifier.predict(vec)[0])
    probabilities = classifier.predict_proba(vec)[0]
    class_probs = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(classifier.classes_, probabilities)
    }
    lex_score = compute_lexicon_score(cleaned)
    lex_label = score_to_label(lex_score)

    return {
        "cleaned_text": cleaned,
        "predicted_label": predicted_label,
        "confidence": float(probabilities.max()),
        "class_probabilities": class_probs,
        "lexicon_score": lex_score,
        "lexicon_label": lex_label,
    }
