"""End-to-end pipeline runner: Scrape -> Clean -> Sentiment Analysis -> LDA & LSA Topic Modeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.cleaner import clean_dataset
from src.scraper import scrape_books
from src.sentiment import run_sentiment_analysis
from src.topic_modeling import run_topic_modeling


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full AI Scraping, Sentiment, and Topic pipeline.")
    parser.add_argument("--pages", type=int, default=8, help="Catalog pages to scrape.")
    parser.add_argument("--limit", type=int, default=150, help="Max books to scrape.")
    parser.add_argument("--topics", type=int, default=5, help="Number of LDA/LSA topics.")
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip web scraping and reuse existing data/raw_reviews.csv.",
    )
    args = parser.parse_args()

    raw_path = Path("data/raw_reviews.csv")
    clean_path = Path("data/cleaned_reviews.csv")
    sentiment_path = Path("data/sentiment_results.csv")
    topic_path = Path("data/topic_results.csv")
    metrics_path = Path("outputs/sentiment_metrics.json")
    topic_summary_path = Path("outputs/topic_summary.json")
    figures_dir = Path("outputs/figures")

    if args.skip_scrape and raw_path.exists():
        print(f"Using existing scraped dataset: {raw_path}")
        raw_df = pd.read_csv(raw_path)
    else:
        raw_df = scrape_books(max_pages=args.pages, limit=args.limit)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(raw_path, index=False, encoding="utf-8")
        print(f"Scraped {len(raw_df)} records -> {raw_path}")

    cleaned_df = clean_dataset(raw_df)
    cleaned_df.to_csv(clean_path, index=False, encoding="utf-8")
    print(f"Cleaned {len(cleaned_df)} records -> {clean_path}")

    sentiment_df, sentiment_summary = run_sentiment_analysis(cleaned_df, figures_dir=figures_dir)
    sentiment_df.to_csv(sentiment_path, index=False, encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(sentiment_summary, indent=2), encoding="utf-8")
    best_model = sentiment_summary["best_model"]
    print(
        f"Sentiment complete | Best: {best_model} | "
        f"Accuracy: {sentiment_summary['models'][best_model]['accuracy']:.2%} | "
        f"Macro F1: {sentiment_summary['models'][best_model]['macro_f1']:.2%}"
    )

    topic_df, topic_summary = run_topic_modeling(
        sentiment_df, n_topics=args.topics, figures_dir=figures_dir
    )
    topic_df.to_csv(topic_path, index=False, encoding="utf-8")
    topic_summary_path.write_text(json.dumps(topic_summary, indent=2), encoding="utf-8")
    print(
        f"Topic modeling complete | LDA Perplexity: {topic_summary['lda']['perplexity']} | "
        f"LSA Explained Variance: {topic_summary['lsa']['explained_variance_ratio_sum']:.2%}"
    )


if __name__ == "__main__":
    main()
