# AI Web Scraping, Sentiment Analysis & Topic Modeling (LDA vs LSA)

An end-to-end NLP & Machine Learning project that scrapes book descriptions and star ratings from `books.toscrape.com`, cleans and normalizes the text, performs **Sentiment Analysis** (Lexicon-based + Supervised TF-IDF classification), and compares **LDA (Latent Dirichlet Allocation)** and **LSA (Latent Semantic Analysis / TruncatedSVD)** topic models, complete with an interactive **Streamlit Dashboard**.

---

## Project Structure

```text
e:\Sic Project\
├── app.py                        # Interactive Streamlit dashboard
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation & report
├── src/
│   ├── __init__.py
│   ├── scraper.py                # Web scraper (requests + BeautifulSoup4)
│   ├── cleaner.py                # Text cleaning & stopword removal
│   ├── sentiment.py              # Lexicon + TF-IDF Sentiment Analysis
│   ├── topic_modeling.py         # LDA & LSA Topic Modeling + Comparison
│   └── run_pipeline.py           # End-to-end pipeline orchestrator
├── data/
│   ├── raw_reviews.csv           # 150 scraped book records
│   ├── cleaned_reviews.csv       # Cleaned & normalized text dataset
│   ├── sentiment_results.csv     # Sentiment labels, predictions & lexicon scores
│   └── topic_results.csv         # Final dataset with LDA & LSA topic assignments
└── outputs/
    ├── sentiment_metrics.json    # Accuracy, Macro F1, confusion matrix
    ├── topic_summary.json        # LDA & LSA topics, perplexity, explained variance
    └── figures/
        ├── sentiment_distribution.png
        ├── confusion_matrix.png
        ├── lda_topics.png
        ├── lsa_topics.png
        └── sentiment_by_topic.png
```

---

## Pipeline Overview

1. **Web Scraping (`src/scraper.py`)**
   - Scrapes 150 books across 8 catalog pages of `books.toscrape.com`.
   - Extracts `title`, `category`, `rating` (1–5 stars), `price`, `review_text` (product description), and `url`.

2. **Text Cleaning & Preprocessing (`src/cleaner.py`)**
   - Unescapes HTML entities, lowercases text, removes URLs, HTML tags, punctuation, and numbers.
   - Filters English stopwords and short tokens (`len <= 2`), producing `cleaned_text` and word-count features.

3. **Sentiment Analysis (`src/sentiment.py`)**
   - Maps star ratings to ground-truth sentiment classes:
     - **Negative** (1–2 stars): `64` records
     - **Neutral** (3 stars): `29` records
     - **Positive** (4–5 stars): `57` records
   - Computes a rule-based **Lexicon Polarity Score** (`[-1, +1]`).
   - Trains and evaluates **Logistic Regression** and **Multinomial Naive Bayes** on TF-IDF (unigrams + bigrams) with an 80/20 stratified split:
     - **LogisticRegression**: `46.67%` Accuracy, `35.17%` Macro F1 (selected as best model)
     - **MultinomialNB**: `46.67%` Accuracy, `34.85%` Macro F1
   - *(Note: Book blurbs are descriptive rather than explicit opinion reviews, which naturally limits star-rating predictability from blurb text alone.)*

4. **Topic Modeling: LDA vs LSA (`src/topic_modeling.py`)**
   - Fits both **LDA** (`CountVectorizer` + `LatentDirichletAllocation`, 5 topics) and **LSA** (`TfidfVectorizer` + `TruncatedSVD`, 5 components) over a `1,972`-term vocabulary.
   - **LDA** (Probabilistic generative model):
     - Perplexity: `1835.8` | Log-Likelihood: `-83569.43`
     - Produces balanced, interpretable topic clusters (e.g., *Food/Recipes*, *Dark/Fantasy*, *God/Series/Graphic*, *Shakespeare/Secret/Fear*, *Family/Love/Music*).
   - **LSA** (Linear-algebraic SVD over TF-IDF):
     - Total Explained Variance: `5.18%`
     - Captures sharp niche clusters (e.g., *Recipes/Cookbook/Baking*, *Summer/Camp/Lumberjanes*, *Poetry/Shakespeare*), while placing broader descriptions into a dominant general component.

---

## How to Run

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the full pipeline** (scraping + cleaning + sentiment + LDA/LSA):
   ```bash
   python -m src.run_pipeline --pages 8 --limit 150 --topics 5
   ```
   To reuse the already-scraped `data/raw_reviews.csv` without hitting the network:
   ```bash
   python -m src.run_pipeline --skip-scrape --topics 5
   ```

3. **Launch the Interactive Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```
