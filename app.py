"""Interactive Streamlit Dashboard for Web Scraping, Sentiment Analysis & Topic Modeling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.cleaner import clean_text
from src.sentiment import compute_lexicon_score, score_to_label

st.set_page_config(
    page_title="AI Review Intelligence: Sentiment & Topic Modeling",
    page_icon="📚",
    layout="wide",
)

DATA_PATH = Path("data/topic_results.csv")
SENTIMENT_METRICS_PATH = Path("outputs/sentiment_metrics.json")
TOPIC_SUMMARY_PATH = Path("outputs/topic_summary.json")
FIGURES_DIR = Path("outputs/figures")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, dict, dict]:
    df = pd.read_csv(DATA_PATH)
    sentiment_metrics = json.loads(SENTIMENT_METRICS_PATH.read_text(encoding="utf-8"))
    topic_summary = json.loads(TOPIC_SUMMARY_PATH.read_text(encoding="utf-8"))
    return df, sentiment_metrics, topic_summary


@st.cache_resource
def train_live_classifier(df: pd.DataFrame) -> tuple[TfidfVectorizer, LogisticRegression]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2)
    X = vec.fit_transform(df["cleaned_text"].fillna(""))
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X, df["sentiment_label"])
    return vec, clf


def main() -> None:
    st.title("📚 AI Web Scraping, Sentiment Analysis & Topic Modeling (LDA vs LSA)")
    st.caption("Source: books.toscrape.com | Pipeline: BeautifulSoup -> Text Cleaning -> TF-IDF Sentiment -> LDA & LSA")

    if not DATA_PATH.exists():
        st.error("Pipeline outputs not found. Run `python -m src.run_pipeline` first.")
        return

    df, sentiment_metrics, topic_summary = load_data()

    # Top KPIs
    best_model = sentiment_metrics["best_model"]
    best_acc = sentiment_metrics["models"][best_model]["accuracy"]
    best_f1 = sentiment_metrics["models"][best_model]["macro_f1"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Scraped & Cleaned Records", f"{len(df)}")
    col2.metric("Best Sentiment Model", best_model)
    col3.metric("Test Accuracy / Macro F1", f"{best_acc:.1%} / {best_f1:.1%}")
    col4.metric(
        "LSA Explained Variance",
        f"{topic_summary['lsa']['explained_variance_ratio_sum']:.1%}",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Overview & Data", "💬 Sentiment Analysis", "🧠 LDA vs LSA Topics", "🔮 Live Predictor"]
    )

    with tab1:
        st.subheader("Raw vs Cleaned Dataset Explorer")
        cat_filter = st.multiselect(
            "Filter by Category",
            options=sorted(df["category"].dropna().unique()),
            default=[],
        )
        sent_filter = st.multiselect(
            "Filter by Sentiment",
            options=["Positive", "Neutral", "Negative"],
            default=[],
        )
        filtered = df.copy()
        if cat_filter:
            filtered = filtered[filtered["category"].isin(cat_filter)]
        if sent_filter:
            filtered = filtered[filtered["sentiment_label"].isin(sent_filter)]

        st.dataframe(
            filtered[
                [
                    "title",
                    "category",
                    "rating",
                    "sentiment_label",
                    "predicted_sentiment",
                    "lda_topic_label",
                    "lsa_topic_label",
                    "review_text",
                    "cleaned_text",
                ]
            ],
            use_container_width=True,
            height=420,
        )

    with tab2:
        st.subheader("Supervised Sentiment Classification & Lexicon Scoring")
        model_rows = [
            {
                "Model": name,
                "Accuracy": f"{metrics['accuracy']:.2%}",
                "Macro F1": f"{metrics['macro_f1']:.2%}",
            }
            for name, metrics in sentiment_metrics["models"].items()
        ]
        st.table(pd.DataFrame(model_rows))

        c1, c2 = st.columns(2)
        dist_img = FIGURES_DIR / "sentiment_distribution.png"
        cm_img = FIGURES_DIR / "confusion_matrix.png"
        if dist_img.exists():
            c1.image(str(dist_img), caption="Sentiment Class Distribution")
        if cm_img.exists():
            c2.image(str(cm_img), caption=f"Confusion Matrix ({best_model})")

    with tab3:
        st.subheader("Topic Modeling Comparison: LDA vs LSA")
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("### 🔵 LDA (Latent Dirichlet Allocation)")
            st.write(f"- **Perplexity:** `{topic_summary['lda']['perplexity']}`")
            st.write(f"- **Log-Likelihood:** `{topic_summary['lda']['log_likelihood']}`")
            for topic in topic_summary["lda"]["topics"]:
                st.write(f"**{topic['label']}** — `{', '.join(topic['top_terms'])}`")
            lda_img = FIGURES_DIR / "lda_topics.png"
            if lda_img.exists():
                st.image(str(lda_img))

        with m2:
            st.markdown("### 🟣 LSA (Latent Semantic Analysis / TruncatedSVD)")
            st.write(
                f"- **Total Explained Variance:** `{topic_summary['lsa']['explained_variance_ratio_sum']:.2%}`"
            )
            for topic in topic_summary["lsa"]["topics"]:
                st.write(f"**{topic['label']}** — `{', '.join(topic['top_terms'])}`")
            lsa_img = FIGURES_DIR / "lsa_topics.png"
            if lsa_img.exists():
                st.image(str(lsa_img))

        st.divider()
        sbt_img = FIGURES_DIR / "sentiment_by_topic.png"
        if sbt_img.exists():
            st.image(str(sbt_img), caption="Sentiment Breakdown Across Discovered LDA Topics")

    with tab4:
        st.subheader("Test Sentiment Prediction on Custom Review Text")
        user_input = st.text_area(
            "Enter a book or product review:",
            value="This novel is a brilliant, captivating masterpiece with unforgettable characters!",
            height=120,
        )
        if st.button("Analyze Sentiment"):
            cleaned = clean_text(user_input)
            vec, clf = train_live_classifier(df)
            pred = clf.predict(vec.transform([cleaned]))[0]
            probs = clf.predict_proba(vec.transform([cleaned]))[0]
            lex_score = compute_lexicon_score(cleaned)
            lex_label = score_to_label(lex_score)

            r1, r2, r3 = st.columns(3)
            r1.metric("ML Predicted Sentiment", pred)
            r2.metric("Model Confidence", f"{probs.max():.1%}")
            r3.metric("Lexicon Sentiment (Score)", f"{lex_label} ({lex_score:+.2f})")
            st.write("**Cleaned Tokens:**", f"`{cleaned}`")


if __name__ == "__main__":
    main()
