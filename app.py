"""Interactive Streamlit Dashboard for Web Scraping, Sentiment Analysis & Topic Modeling."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.handlers import (
    FIGURES_DIR,
    artifacts_ready,
    build_model_comparison_table,
    build_topic_table,
    filter_reviews,
    handle_live_prediction,
    load_dashboard_data,
    train_sentiment_predictor,
)

st.set_page_config(
    page_title="Review Intelligence | Sentiment & Topic Modeling",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-header {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.06), rgba(59, 130, 246, 0.06));
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.8;
        margin: 0;
    }
    .kpi-card {
        padding: 1rem 1.15rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background-color: rgba(128, 128, 128, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.7;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0;
    }
    .kpi-meta {
        font-size: 0.8rem;
        opacity: 0.72;
        margin-top: 0.2rem;
    }
    .section-card {
        padding: 1.1rem 1.25rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 1rem;
    }
</style>
"""


@st.cache_data
def cached_load_data():
    return load_dashboard_data()


@st.cache_resource
def cached_predictor(df: pd.DataFrame):
    return train_sentiment_predictor(df)


def render_kpi_card(label: str, value: str, meta: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-title">Review Intelligence: Sentiment Analysis & Topic Modeling</div>
            <p class="hero-subtitle">
                Source: books.toscrape.com | Pipeline: Web Scraping -> Text Cleaning -> TF-IDF Sentiment -> LDA & LSA Comparison
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts_ready():
        st.error("Pipeline outputs not found. Run `python -m src.run_pipeline` first.")
        return

    df, sentiment_metrics, topic_summary = cached_load_data()
    best_model = sentiment_metrics["best_model"]
    best_acc = sentiment_metrics["models"][best_model]["accuracy"]
    best_f1 = sentiment_metrics["models"][best_model]["macro_f1"]

    # Sidebar Controls
    with st.sidebar:
        st.header("Filters & Controls")
        all_categories = sorted(df["category"].dropna().unique())
        selected_categories = st.multiselect(
            "Book Categories",
            options=all_categories,
            default=[],
            placeholder="All categories",
        )
        selected_sentiments = st.multiselect(
            "Sentiment Class",
            options=["Positive", "Neutral", "Negative"],
            default=[],
            placeholder="All sentiments",
        )
        search_query = st.text_input(
            "Search Title or Description",
            placeholder="Type keyword...",
        )
        st.divider()
        st.caption("Model Configuration")
        st.text(f"Records: {len(df)}")
        st.text(f"Topics (LDA / LSA): {topic_summary['n_topics']}")
        st.text(f"Vocabulary Size: {topic_summary['vocabulary_size_lda']}")

    filtered_df = filter_reviews(
        df, selected_categories, selected_sentiments, search_query
    )

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Dataset Records",
            f"{len(filtered_df)} / {len(df)}",
            "Filtered vs Total Scraped",
        )
    with c2:
        render_kpi_card(
            "Best Sentiment Model",
            best_model,
            f"Accuracy: {best_acc:.1%} | Macro F1: {best_f1:.1%}",
        )
    with c3:
        render_kpi_card(
            "LDA Perplexity",
            f"{topic_summary['lda']['perplexity']}",
            f"Log-Likelihood: {topic_summary['lda']['log_likelihood']}",
        )
    with c4:
        render_kpi_card(
            "LSA Explained Variance",
            f"{topic_summary['lsa']['explained_variance_ratio_sum']:.2%}",
            f"Across {topic_summary['n_topics']} SVD components",
        )

    st.write("")

    tab_overview, tab_sentiment, tab_topics, tab_predict, tab_data = st.tabs(
        [
            "Overview",
            "Sentiment Analysis",
            "LDA vs LSA Topics",
            "Live Predictor",
            "Data Explorer",
        ]
    )

    with tab_overview:
        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Sentiment Distribution")
            dist_img = FIGURES_DIR / "sentiment_distribution.png"
            if dist_img.exists():
                st.image(str(dist_img), use_container_width=True)
        with right:
            st.subheader("Sentiment Across LDA Topics")
            sbt_img = FIGURES_DIR / "sentiment_by_topic.png"
            if sbt_img.exists():
                st.image(str(sbt_img), use_container_width=True)

        st.subheader("Category Breakdown")
        cat_counts = (
            filtered_df["category"]
            .value_counts()
            .head(12)
            .sort_values(ascending=True)
        )
        if not cat_counts.empty:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.barh(cat_counts.index, cat_counts.values, color="#3b82f6", edgecolor="#1e293b", linewidth=0.6)
            ax.set_xlabel("Number of Books")
            ax.set_title("Top Categories in Selection", fontsize=12, fontweight="bold")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("No records match the current filter selection.")

    with tab_sentiment:
        st.subheader("Model Performance Comparison")
        model_df = build_model_comparison_table(sentiment_metrics)
        st.dataframe(model_df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader(f"Confusion Matrix ({best_model})")
            cm_img = FIGURES_DIR / "confusion_matrix.png"
            if cm_img.exists():
                st.image(str(cm_img), use_container_width=True)
        with col_b:
            st.subheader("Per-Class Metrics")
            report = sentiment_metrics["models"][best_model]["classification_report"]
            class_rows = [
                {
                    "Class": cls,
                    "Precision": f"{report[cls]['precision']:.2%}",
                    "Recall": f"{report[cls]['recall']:.2%}",
                    "F1-Score": f"{report[cls]['f1-score']:.2%}",
                    "Support": int(report[cls]["support"]),
                }
                for cls in sentiment_metrics["labels"]
                if cls in report
            ]
            st.dataframe(
                pd.DataFrame(class_rows), use_container_width=True, hide_index=True
            )

    with tab_topics:
        st.subheader("Topic Modeling Comparison: LDA vs LSA")
        lda_col, lsa_col = st.columns(2)

        with lda_col:
            st.markdown("#### LDA (Latent Dirichlet Allocation)")
            st.caption(
                f"Perplexity: {topic_summary['lda']['perplexity']} | "
                f"Log-Likelihood: {topic_summary['lda']['log_likelihood']}"
            )
            st.dataframe(
                build_topic_table(topic_summary, "lda"),
                use_container_width=True,
                hide_index=True,
            )
            lda_img = FIGURES_DIR / "lda_topics.png"
            if lda_img.exists():
                st.image(str(lda_img), use_container_width=True)

        with lsa_col:
            st.markdown("#### LSA (Latent Semantic Analysis / TruncatedSVD)")
            st.caption(
                f"Total Explained Variance: {topic_summary['lsa']['explained_variance_ratio_sum']:.2%}"
            )
            st.dataframe(
                build_topic_table(topic_summary, "lsa"),
                use_container_width=True,
                hide_index=True,
            )
            lsa_img = FIGURES_DIR / "lsa_topics.png"
            if lsa_img.exists():
                st.image(str(lsa_img), use_container_width=True)

    with tab_predict:
        st.subheader("Live Review Sentiment Predictor")
        st.caption(
            "Test the trained TF-IDF + LogisticRegression classifier and lexicon scorer on custom text."
        )
        sample_text = (
            "This novel is a brilliant, captivating masterpiece with unforgettable characters."
        )
        user_input = st.text_area("Review or Description Text", value=sample_text, height=130)

        if st.button("Analyze Sentiment", type="primary"):
            if not user_input.strip():
                st.warning("Please enter some text to analyze.")
            else:
                vec, clf = cached_predictor(df)
                result = handle_live_prediction(user_input, vec, clf)

                p1, p2, p3 = st.columns(3)
                with p1:
                    render_kpi_card(
                        "ML Predicted Class",
                        result["predicted_label"],
                        f"Confidence: {result['confidence']:.1%}",
                    )
                with p2:
                    render_kpi_card(
                        "Lexicon Sentiment",
                        result["lexicon_label"],
                        f"Polarity Score: {result['lexicon_score']:+.2f}",
                    )
                with p3:
                    probs_str = " | ".join(
                        f"{k}: {v:.0%}" for k, v in result["class_probabilities"].items()
                    )
                    render_kpi_card("Class Probabilities", "Distribution", probs_str)

                st.write("")
                st.markdown("**Preprocessed Tokens**")
                st.code(result["cleaned_text"] or "(no tokens remaining after stopword removal)")

    with tab_data:
        st.subheader("Raw vs Cleaned Dataset Explorer")
        display_cols = [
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
        st.dataframe(
            filtered_df[display_cols],
            use_container_width=True,
            height=480,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
