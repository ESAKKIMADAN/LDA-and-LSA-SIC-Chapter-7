"""Web scraper for collecting book descriptions and ratings from books.toscrape.com."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://books.toscrape.com/"
RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5,
}


def fetch_soup(session: requests.Session, url: str, timeout: int = 15) -> BeautifulSoup:
    """Fetch a URL and return a parsed BeautifulSoup object."""
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    response.encoding = "utf-8"
    return BeautifulSoup(response.text, "html.parser")


def parse_book_detail(session: requests.Session, book_url: str) -> dict[str, Any] | None:
    """Parse title, category, rating, price, and description from a book detail page."""
    soup = fetch_soup(session, book_url)

    title_el = soup.select_one("div.product_main h1")
    price_el = soup.select_one("div.product_main p.price_color")
    rating_el = soup.select_one("div.product_main p.star-rating")
    breadcrumb_links = soup.select("ul.breadcrumb li a")
    desc_header = soup.select_one("div#product_description")

    if not title_el or not rating_el:
        return None

    description = ""
    if desc_header:
        desc_p = desc_header.find_next_sibling("p")
        if desc_p:
            description = desc_p.get_text(strip=True)

    if not description:
        return None

    rating_word = next(
        (cls for cls in rating_el.get("class", []) if cls in RATING_MAP),
        "Three",
    )
    category = breadcrumb_links[2].get_text(strip=True) if len(breadcrumb_links) >= 3 else "Unknown"
    price_text = price_el.get_text(strip=True) if price_el else ""

    return {
        "title": title_el.get_text(strip=True),
        "category": category,
        "rating": RATING_MAP[rating_word],
        "rating_label": rating_word,
        "price": price_text,
        "review_text": description,
        "url": book_url,
    }


def scrape_books(max_pages: int = 8, limit: int | None = None) -> pd.DataFrame:
    """Scrape book records across catalog pages and return a DataFrame."""
    records: list[dict[str, Any]] = []
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            )
        }
    )

    next_url: str | None = urljoin(BASE_URL, "catalogue/page-1.html")
    pages_scraped = 0

    while next_url and pages_scraped < max_pages:
        pages_scraped += 1
        print(f"Scraping catalog page {pages_scraped}: {next_url}")
        soup = fetch_soup(session, next_url)

        for article in soup.select("article.product_pod h3 a"):
            href = article.get("href")
            if not href:
                continue
            book_url = urljoin(next_url, href)
            try:
                record = parse_book_detail(session, book_url)
            except requests.RequestException as exc:
                print(f"Skipping {book_url}: {exc}")
                continue

            if record:
                records.append(record)
                if limit and len(records) >= limit:
                    return pd.DataFrame(records)

        next_btn = soup.select_one("li.next a")
        next_url = urljoin(next_url, next_btn["href"]) if next_btn and next_btn.get("href") else None

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape book reviews/descriptions.")
    parser.add_argument("--pages", type=int, default=8, help="Number of catalog pages to scrape.")
    parser.add_argument("--limit", type=int, default=150, help="Maximum number of books to collect.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw_reviews.csv"),
        help="Output CSV path.",
    )
    args = parser.parse_args()

    df = scrape_books(max_pages=args.pages, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Saved {len(df)} scraped records to {args.output}")


if __name__ == "__main__":
    main()
