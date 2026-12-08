"""Text cleaning and preprocessing pipeline for scraped review/description data."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

CUSTOM_STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "also",
    "would",
    "could",
    "should",
    "one",
    "two",
    "three",
    "many",
    "much",
    "even",
    "still",
    "like",
    "get",
    "make",
    "made",
    "way",
    "well",
}


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Normalize, strip noise, and optionally remove stopwords from raw text."""
    if not isinstance(text, str):
        return ""

    text = html.unescape(text).lower()
    text = URL_PATTERN.sub(" ", text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    if not remove_stopwords:
        return text

    tokens = [
        token
        for token in text.split()
        if len(token) > 2 and token not in CUSTOM_STOPWORDS
    ]
    return " ".join(tokens)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw scraped DataFrame and add normalized text features."""
    cleaned = df.copy()
    cleaned = cleaned.dropna(subset=["review_text", "rating"])
    cleaned["review_text"] = cleaned["review_text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["review_text"].str.len() > 20]
    cleaned = cleaned.drop_duplicates(subset=["title", "review_text"]).reset_index(drop=True)

    cleaned["cleaned_text"] = cleaned["review_text"].apply(lambda t: clean_text(t, remove_stopwords=True))
    cleaned["normalized_text"] = cleaned["review_text"].apply(lambda t: clean_text(t, remove_stopwords=False))
    cleaned["word_count_raw"] = cleaned["review_text"].str.split().str.len()
    cleaned["word_count_clean"] = cleaned["cleaned_text"].str.split().str.len()
    cleaned = cleaned[cleaned["word_count_clean"] >= 5].reset_index(drop=True)
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean scraped review text.")
    parser.add_argument("--input", type=Path, default=Path("data/raw_reviews.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/cleaned_reviews.csv"))
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    cleaned_df = clean_dataset(raw_df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Cleaned {len(cleaned_df)} records (from {len(raw_df)} raw) -> {args.output}")


if __name__ == "__main__":
    main()
