"""Topic modeling module: Latent Dirichlet Allocation (LDA) and Latent Semantic Analysis (LSA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer

TOPIC_STOPWORDS = list(
    set(ENGLISH_STOP_WORDS)
    | {
        "new", "life", "world", "book", "books", "story", "stories",
        "time", "year", "years", "author", "read", "reader", "readers",
        "novel", "work", "day", "people", "man", "woman", "young",
    }
)


def extract_top_terms(
    components: np.ndarray,
    feature_names: np.ndarray,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Extract top-N weighted terms for each topic/component."""
    topics: list[dict[str, Any]] = []
    for idx, weights in enumerate(components):
        top_indices = np.argsort(weights)[::-1][:top_n]
        terms = [str(feature_names[i]) for i in top_indices]
        scores = [round(float(weights[i]), 4) for i in top_indices]
        topics.append(
            {
                "topic_id": idx,
                "label": f"Topic {idx + 1}: {', '.join(terms[:3])}",
                "top_terms": terms,
                "weights": scores,
            }
        )
    return topics


def save_topic_bar_chart(
    topics: list[dict[str, Any]],
    title: str,
    out_path: Path,
    color: str,
) -> None:
    """Plot a grid of horizontal bar charts showing top terms for each topic."""
    n_topics = len(topics)
    cols = min(3, n_topics)
    rows = (n_topics + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, topic in enumerate(topics):
        ax = axes_flat[idx]
        terms = topic["top_terms"][::-1]
        weights = topic["weights"][::-1]
        ax.barh(terms, weights, color=color, alpha=0.85, edgecolor="#2c3e50")
        ax.set_title(f"Topic {idx + 1}", fontsize=11, fontweight="bold")
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    for idx in range(n_topics, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_sentiment_by_topic_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Save a stacked bar chart of Sentiment distribution across LDA topics."""
    if "sentiment_label" not in df.columns or "lda_topic_label" not in df.columns:
        return

    ct = pd.crosstab(df["lda_topic_label"], df["sentiment_label"])
    for col in ["Negative", "Neutral", "Positive"]:
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["Negative", "Neutral", "Positive"]]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ct.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#e74c3c", "#f39c12", "#2ecc71"],
        edgecolor="#2c3e50",
        linewidth=0.6,
    )
    ax.set_title("Sentiment Breakdown Across Discovered LDA Topics", fontsize=13, fontweight="bold")
    ax.set_xlabel("Discovered Topic")
    ax.set_ylabel("Document Count")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Sentiment")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_topic_modeling(
    df: pd.DataFrame,
    n_topics: int = 5,
    top_n_terms: int = 8,
    figures_dir: Path = Path("outputs/figures"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit both LDA and LSA topic models, assign dominant topics, and compare them."""
    result_df = df.copy()
    texts = result_df["cleaned_text"].fillna("")

    # 1. LDA (CountVectorizer + LatentDirichletAllocation)
    count_vec = CountVectorizer(
        max_df=0.35, min_df=2, max_features=2500, stop_words=TOPIC_STOPWORDS
    )
    doc_term_matrix = count_vec.fit_transform(texts)
    lda_model = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        learning_method="batch",
        max_iter=30,
    )
    lda_doc_topics = lda_model.fit_transform(doc_term_matrix)
    lda_topics = extract_top_terms(
        lda_model.components_,
        count_vec.get_feature_names_out(),
        top_n=top_n_terms,
    )

    lda_dominant = lda_doc_topics.argmax(axis=1)
    result_df["lda_topic_id"] = lda_dominant
    result_df["lda_topic_label"] = [lda_topics[i]["label"] for i in lda_dominant]
    result_df["lda_topic_confidence"] = lda_doc_topics.max(axis=1).round(4)

    # 2. LSA (TfidfVectorizer + TruncatedSVD)
    tfidf_vec = TfidfVectorizer(
        max_df=0.35, min_df=2, max_features=2500, stop_words=TOPIC_STOPWORDS
    )
    tfidf_matrix = tfidf_vec.fit_transform(texts)
    lsa_model = TruncatedSVD(n_components=n_topics, random_state=42)
    lsa_doc_topics = lsa_model.fit_transform(tfidf_matrix)
    lsa_topics = extract_top_terms(
        np.abs(lsa_model.components_),
        tfidf_vec.get_feature_names_out(),
        top_n=top_n_terms,
    )

    lsa_dominant = np.abs(lsa_doc_topics).argmax(axis=1)
    result_df["lsa_topic_id"] = lsa_dominant
    result_df["lsa_topic_label"] = [lsa_topics[i]["label"] for i in lsa_dominant]
    result_df["lsa_topic_strength"] = np.abs(lsa_doc_topics).max(axis=1).round(4)

    # Save visualizations
    save_topic_bar_chart(
        lda_topics,
        f"LDA Topic Modeling (Top {top_n_terms} Keywords per Topic)",
        figures_dir / "lda_topics.png",
        color="#3498db",
    )
    save_topic_bar_chart(
        lsa_topics,
        f"LSA Topic Modeling (Top {top_n_terms} Keywords per Component)",
        figures_dir / "lsa_topics.png",
        color="#9b59b6",
    )
    save_sentiment_by_topic_chart(result_df, figures_dir / "sentiment_by_topic.png")

    summary = {
        "n_topics": n_topics,
        "vocabulary_size_lda": int(len(count_vec.get_feature_names_out())),
        "vocabulary_size_lsa": int(len(tfidf_vec.get_feature_names_out())),
        "lda": {
            "perplexity": round(float(lda_model.perplexity(doc_term_matrix)), 2),
            "log_likelihood": round(float(lda_model.score(doc_term_matrix)), 2),
            "topic_counts": result_df["lda_topic_label"].value_counts().to_dict(),
            "topics": lda_topics,
        },
        "lsa": {
            "explained_variance_ratio_sum": round(
                float(lsa_model.explained_variance_ratio_.sum()), 4
            ),
            "explained_variance_per_topic": [
                round(float(v), 4) for v in lsa_model.explained_variance_ratio_
            ],
            "topic_counts": result_df["lsa_topic_label"].value_counts().to_dict(),
            "topics": lsa_topics,
        },
    }
    return result_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LDA and LSA topic modeling.")
    parser.add_argument("--input", type=Path, default=Path("data/sentiment_results.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/topic_results.csv"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/topic_summary.json"))
    parser.add_argument("--figures", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--topics", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    result_df, summary = run_topic_modeling(
        df, n_topics=args.topics, figures_dir=args.figures
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(args.output, index=False, encoding="utf-8")

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"LDA Perplexity: {summary['lda']['perplexity']} | "
        f"LSA Explained Variance: {summary['lsa']['explained_variance_ratio_sum']:.2%}"
    )


if __name__ == "__main__":
    main()
