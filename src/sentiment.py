"""Sentiment analysis module: Lexicon scoring + Supervised ML classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

POSITIVE_WORDS = {
    "amazing", "awesome", "beautiful", "best", "brilliant", "captivating",
    "charming", "classic", "compelling", "delightful", "engaging", "enjoy",
    "enjoyable", "excellent", "extraordinary", "fantastic", "fascinating",
    "favorite", "funny", "genius", "good", "great", "heartwarming", "hilarious",
    "inspiring", "intelligent", "love", "loved", "lovely", "masterpiece",
    "memorable", "moving", "outstanding", "perfect", "powerful", "remarkable",
    "rich", "smart", "stunning", "superb", "thrilling", "triumph", "vivid",
    "warm", "wonderful", "worth", "bright", "hope", "joy", "success", "win",
}

NEGATIVE_WORDS = {
    "awful", "bad", "boring", "broken", "brutal", "cliche", "confusing",
    "cruel", "dark", "dead", "death", "depressing", "difficult", "disappointing",
    "disaster", "dreadful", "dull", "evil", "fail", "failure", "fear", "flawed",
    "grim", "guilt", "hard", "hate", "horrible", "loss", "lost", "murder",
    "pain", "painful", "poor", "predictable", "sad", "shocking", "slow",
    "struggle", "terrible", "tragic", "tragedy", "ugly", "unfortunate",
    "weak", "worst", "wrong", "killer", "crime", "danger", "threat", "war",
}


def rating_to_sentiment(rating: int) -> str:
    """Map 1-5 star rating to Positive, Neutral, or Negative."""
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def compute_lexicon_score(text: str) -> float:
    """Compute a normalized [-1, 1] lexicon polarity score for cleaned text."""
    tokens = str(text).split()
    if not tokens:
        return 0.0
    pos = sum(1 for tok in tokens if tok in POSITIVE_WORDS)
    neg = sum(1 for tok in tokens if tok in NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 4)


def score_to_label(score: float) -> str:
    """Convert numeric lexicon score to sentiment label."""
    if score > 0.1:
        return "Positive"
    if score < -0.1:
        return "Negative"
    return "Neutral"


def save_sentiment_plots(
    df: pd.DataFrame,
    cm: list[list[int]],
    labels: list[str],
    figures_dir: Path,
) -> None:
    """Generate and save sentiment distribution and confusion matrix charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sentiment distribution bar chart
    counts = df["sentiment_label"].value_counts().reindex(labels, fill_value=0)
    colors = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[colors.get(lbl, "#3498db") for lbl in counts.index],
        edgecolor="#2c3e50",
        linewidth=0.8,
    )
    ax.set_title("Sentiment Distribution (Star-Rating Ground Truth)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("Number of Reviews / Descriptions")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(figures_dir / "sentiment_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")
    ax.set_title("Sentiment Classifier Confusion Matrix", fontsize=12, fontweight="bold")

    max_val = max((max(row) for row in cm), default=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i][j]
            color = "white" if val > max_val / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def run_sentiment_analysis(
    df: pd.DataFrame,
    figures_dir: Path = Path("outputs/figures"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run lexicon and supervised TF-IDF sentiment classification."""
    result_df = df.copy()
    result_df["sentiment_label"] = result_df["rating"].astype(int).apply(rating_to_sentiment)
    result_df["lexicon_score"] = result_df["cleaned_text"].apply(compute_lexicon_score)
    result_df["lexicon_sentiment"] = result_df["lexicon_score"].apply(score_to_label)

    labels = ["Negative", "Neutral", "Positive"]
    present_labels = [lbl for lbl in labels if lbl in set(result_df["sentiment_label"])]

    X = result_df["cleaned_text"].fillna("")
    y = result_df["sentiment_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    X_all_vec = vectorizer.transform(X)

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "MultinomialNB": MultinomialNB(alpha=0.5),
    }

    model_metrics: dict[str, Any] = {}
    best_model_name = ""
    best_f1 = -1.0
    best_model = None

    for name, clf in models.items():
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        report = classification_report(
            y_test, preds, labels=present_labels, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, preds, labels=present_labels).tolist()
        model_metrics[name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "classification_report": report,
            "confusion_matrix": cm,
        }
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = clf

    assert best_model is not None
    result_df["predicted_sentiment"] = best_model.predict(X_all_vec)
    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba(X_all_vec)
        result_df["prediction_confidence"] = probs.max(axis=1).round(4)
    else:
        result_df["prediction_confidence"] = 1.0

    best_cm = model_metrics[best_model_name]["confusion_matrix"]
    save_sentiment_plots(result_df, best_cm, present_labels, figures_dir)

    summary = {
        "total_records": int(len(result_df)),
        "class_distribution": result_df["sentiment_label"].value_counts().to_dict(),
        "lexicon_distribution": result_df["lexicon_sentiment"].value_counts().to_dict(),
        "best_model": best_model_name,
        "labels": present_labels,
        "models": model_metrics,
    }
    return result_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sentiment analysis on cleaned text.")
    parser.add_argument("--input", type=Path, default=Path("data/cleaned_reviews.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/sentiment_results.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/sentiment_metrics.json"))
    parser.add_argument("--figures", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    result_df, summary = run_sentiment_analysis(df, figures_dir=args.figures)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(args.output, index=False, encoding="utf-8")

    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    best = summary["best_model"]
    best_acc = summary["models"][best]["accuracy"]
    best_f1 = summary["models"][best]["macro_f1"]
    print(f"Best Sentiment Model: {best} | Accuracy: {best_acc:.2%} | Macro F1: {best_f1:.2%}")


if __name__ == "__main__":
    main()
