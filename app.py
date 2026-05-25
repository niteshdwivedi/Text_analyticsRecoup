import os

import joblib
import pandas as pd
import streamlit as st

from preprocessing_utils import TextPreprocessor


POSITIVE_SAMPLE = (
    "I absolutely loved this movie. The acting was excellent, the story felt fresh, "
    "and I was engaged from beginning to end."
)
NEGATIVE_SAMPLE = (
    "This movie was disappointing and boring. The plot dragged, the characters felt weak, "
    "and I would not recommend it."
)
NEUTRAL_SAMPLE = (
    "The movie runs for around two hours, features a small cast, and focuses on a family "
    "living in a quiet town."
)

TEST_METRICS = {
    "Accuracy": 0.8524,
    "Precision": 0.8372,
    "Recall": 0.8750,
    "F1-Score": 0.8557,
}

CONFUSION_MATRIX = pd.DataFrame(
    [[4149, 851], [625, 4375]],
    index=["Actual Negative", "Actual Positive"],
    columns=["Predicted Negative", "Predicted Positive"],
)

PIPELINE_STEPS = [
    "Normalize text and expand common rating phrases",
    "Remove HTML and tokenize with NLTK",
    "Remove stopwords and lemmatize the cleaned tokens",
    "Transform text into 5000 TF-IDF features",
    "Predict sentiment using Multinomial Naive Bayes",
]


@st.cache_resource
def load_models():
    """Load the trained model and vectorizer."""
    model = joblib.load("models/naive_bayes_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer


def preprocess_text(text):
    """Run the shared preprocessing pipeline."""
    return TextPreprocessor.preprocess_text(text)


def classify_sentiment(probability):
    """Map binary probabilities into positive, negative, or neutral."""
    negative_prob = float(probability[0])
    positive_prob = float(probability[1])
    confidence_margin = abs(positive_prob - negative_prob)
    strongest_signal = max(positive_prob, negative_prob)

    if confidence_margin < 0.15 or strongest_signal < 0.60:
        return "NEUTRAL", strongest_signal
    if positive_prob >= negative_prob:
        return "POSITIVE", positive_prob
    return "NEGATIVE", negative_prob


def validate_review(text):
    """Return a user-friendly validation message when input is too weak."""
    stripped = text.strip()
    if not stripped:
        return "Please enter a movie review before running the analysis."
    if len(stripped) < 20:
        return "Please enter at least 20 characters so the model has enough context."
    if not any(char.isalpha() for char in stripped):
        return "Your review needs some text, not only numbers or symbols."
    return None


def set_sample_text(sample_text):
    st.session_state["review_input"] = sample_text


st.set_page_config(page_title="IMDB Sentiment Classifier", page_icon="🎬", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stHeader"] {
        display: none;
    }
    .block-container {
        padding-top: 0.2rem;
        padding-bottom: 0.8rem;
        max-width: 96vw;
        padding-left: 1cm;
        padding-right: 1cm;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.75rem;
        margin-bottom: 0.3rem;
        border-bottom: 2px solid rgba(148, 163, 184, 0.25);
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.35rem 0;
        height: auto;
        color: #334155;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        color: #1976d2;
    }
    .stTabs [data-baseweb="tab"] p {
        color: inherit !important;
    }
    h4 {
        margin-top: 0.25rem;
        margin-bottom: 0.35rem;
        color: #12263f;
        font-size: 1.05rem;
    }
    p, label {
        margin-bottom: 0.3rem;
    }
    h1, h2, h3, h4, h5, h6,
    label,
    div[data-testid="stMarkdownContainer"],
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li,
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p {
        color: #16324f !important;
    }
    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(96, 165, 250, 0.18), transparent 26%),
            radial-gradient(circle at 92% 0%, rgba(251, 191, 36, 0.14), transparent 18%),
            linear-gradient(180deg, #f8fbff 0%, #eff5fb 100%);
    }
    .hero-card, .info-card {
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid rgba(226, 232, 240, 0.9);
        border-radius: 22px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.06);
    }
    .hero-card {
        margin-bottom: 0.35rem;
    }
    .info-card {
        min-height: auto;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #102a43;
        margin-bottom: 0.25rem;
        line-height: 1.15;
    }
    .hero-subtitle {
        color: #486581;
        font-size: 0.9rem;
        margin-bottom: 0;
    }
    .section-label {
        color: #0b5cab;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .sentiment-chip {
        display: inline-block;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }
    .chip-positive {
        background: #d9fbe8;
        color: #0f7b45;
    }
    .chip-negative {
        background: #ffe1e1;
        color: #ad1d1d;
    }
    .chip-neutral {
        background: #e0f0ff;
        color: #0f4c81;
    }
    .small-note {
        color: #3d5170;
        font-size: 1rem;
        line-height: 1.55;
    }
    .plain-line {
        color: #132238;
        font-size: 0.98rem;
        line-height: 1.5;
        margin-bottom: 0.2rem;
    }
    .plain-line code {
        color: #15803d;
        background: rgba(255, 255, 255, 0.7);
        padding: 0.05rem 0.32rem;
        border-radius: 6px;
    }
    .pipeline-line {
        color: #132238;
        font-size: 0.98rem;
        line-height: 1.42;
        margin-bottom: 0.18rem;
    }
    .compact-panel {
        background: rgba(255, 255, 255, 0.74);
        border: 1px solid rgba(226, 232, 240, 0.85);
        border-radius: 18px;
        padding: 0.85rem 1rem;
    }
    .compact-panel h4 {
        margin-top: 0;
        font-size: 1.2rem;
        color: #12263f !important;
    }
    div[data-testid="stButton"] button {
        padding-top: 0.42rem;
        padding-bottom: 0.42rem;
        border-radius: 12px;
        font-weight: 600;
        white-space: normal;
        line-height: 1.25;
        border: 1px solid rgba(203, 213, 225, 0.9);
        background: #ffffff;
        color: #1e293b !important;
    }
    div[data-testid="stTextArea"] textarea {
        min-height: 88px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.95);
        color: #16324f !important;
        caret-color: #16324f;
    }
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #7b8794 !important;
        opacity: 1;
    }
    div[data-testid="stAlert"] {
        border-radius: 14px;
    }
    div[data-testid="stTextArea"] label,
    div[data-testid="stTextArea"] p,
    div[data-testid="stTextInput"] label,
    div[data-testid="stTextInput"] p,
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] div,
    div[data-testid="stMetricValue"] {
        color: #16324f !important;
    }
    button[kind="primary"] {
        background: #2d7dbc !important;
        border-color: #2d7dbc !important;
        color: #ffffff !important;
    }
    button[kind="primary"]:hover {
        background: #24679d !important;
        border-color: #24679d !important;
    }
    @media (max-width: 900px) {
        .block-container {
            max-width: 100%;
            padding-left: 0.45rem;
            padding-right: 0.45rem;
        }
        .hero-title {
            font-size: 1.45rem;
        }
        .hero-card, .info-card {
            padding: 0.85rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <div class="section-label">Text Analytics Project</div>
        <div class="hero-title">IMDB Sentiment Analysis</div>
        <p class="hero-subtitle">
            Movie review classifier using NLTK preprocessing, TF-IDF features, and Multinomial Naive Bayes.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, vectorizer = load_models()
    tab1, tab2, tab3 = st.tabs(["Prediction Studio", "Project Overview", "Model Insights"])

    with tab1:
        left_col, right_col = st.columns([1.7, 1], gap="medium")

        with left_col:
            st.markdown("#### Review Input")
            st.caption("Try one sample review or paste your own below.")

            sample_col1, sample_col2, sample_col3 = st.columns(3)
            with sample_col1:
                if st.button("Load Positive Sample", use_container_width=True):
                    set_sample_text(POSITIVE_SAMPLE)
            with sample_col2:
                if st.button("Load Negative Sample", use_container_width=True):
                    set_sample_text(NEGATIVE_SAMPLE)
            with sample_col3:
                if st.button("Load Neutral Sample", use_container_width=True):
                    set_sample_text(NEUTRAL_SAMPLE)

            user_input = st.text_area(
                "Enter your movie review",
                key="review_input",
                placeholder="Example: The film had strong visuals and good acting, but the pacing felt slow in the middle.",
                height=88,
            )

            validation_message = validate_review(user_input)
            analyze = st.button("Analyze Sentiment", type="primary", use_container_width=True)

            if not user_input.strip():
                st.info("Paste a review or use one of the sample buttons to start testing the classifier.")

            if analyze:
                if validation_message:
                    st.warning(validation_message)
                else:
                    processed_text = preprocess_text(user_input)
                    text_tfidf = vectorizer.transform([processed_text])
                    probability = model.predict_proba(text_tfidf)[0]
                    sentiment_label, confidence_score = classify_sentiment(probability)

                    st.divider()

                    chip_class = {
                        "POSITIVE": "chip-positive",
                        "NEGATIVE": "chip-negative",
                        "NEUTRAL": "chip-neutral",
                    }[sentiment_label]
                    st.markdown(
                        f'<span class="sentiment-chip {chip_class}">{sentiment_label} SENTIMENT</span>',
                        unsafe_allow_html=True,
                    )

                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    metric_col1.metric("Confidence", f"{confidence_score * 100:.2f}%")
                    metric_col2.metric("Positive Score", f"{probability[1] * 100:.2f}%")
                    metric_col3.metric("Negative Score", f"{probability[0] * 100:.2f}%")

                    st.markdown("#### Sentiment Score Breakdown")
                    chart_data = pd.DataFrame(
                        {
                            "Sentiment": ["Negative", "Neutral Band", "Positive"],
                            "Score": [
                                probability[0],
                                max(0.0, 1.0 - abs(probability[1] - probability[0])),
                                probability[1],
                            ],
                        }
                    ).set_index("Sentiment")
                    st.bar_chart(chart_data, color="#0f4c81")

                    summary_message = {
                        "POSITIVE": "The review contains a clearly favorable signal.",
                        "NEGATIVE": "The review contains a clearly unfavorable signal.",
                        "NEUTRAL": "The review looks balanced or too mixed for a strong positive/negative call.",
                    }[sentiment_label]
                    st.caption(summary_message)

                    with st.expander("View Preprocessed Text"):
                        st.write(processed_text)

        with right_col:
            st.markdown(
                """
                <div class="info-card">
                    <div class="section-label">How Neutral Works</div>
                    <p class="small-note">
                        This project was originally trained as a binary classifier. To make the app more
                        practical, the interface labels a review as <strong>Neutral</strong> when the positive
                        and negative probabilities are too close or when the model confidence is weak.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            pipeline_lines = "".join(
                f'<div class="pipeline-line">{index}. {step}</div>'
                for index, step in enumerate(PIPELINE_STEPS, start=1)
            )
            st.markdown(
                f"""
                <div class="compact-panel">
                    <h4>Quick Conditions</h4>
                    <div class="plain-line"><code>Positive</code> when the positive score is clearly stronger.</div>
                    <div class="plain-line"><code>Negative</code> when the negative score is clearly stronger.</div>
                    <div class="plain-line"><code>Neutral</code> when both scores are close or the model is uncertain.</div>
                    <h4>Preprocessing Pipeline</h4>
                    {pipeline_lines}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab2:
        about_col, details_col = st.columns([1.05, 0.95], gap="large")

        with about_col:
            st.markdown(
                """
                <div class="info-card">
                    <div class="section-label">About Project</div>
                    <p class="small-note">
                        This application demonstrates a complete text analytics workflow for IMDB review
                        classification, from preprocessing through deployment. It is designed for academic
                        presentation while still feeling usable as a small real-world demo.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### What This App Covers")
            st.write("Text preprocessing with tokenization, stopword removal, and lemmatization.")
            st.write("TF-IDF vectorization with 5000 features and unigram-bigram support.")
            st.write("Naive Bayes classification for fast and interpretable sentiment prediction.")
            st.write("Interactive prediction flow for testing custom movie reviews.")

        with details_col:
            st.markdown("#### Submission Details")
            st.write("`Course:` CSI-323 Text Analytics")
            st.write("`Student:` Nitesh Dwivedi")
            st.write("`Registration:` 12317648")
            st.write("`Section:` 223BD")
            st.write("`Submitted To:` Mr. Dharmendrer")
            st.write("`University:` Lovely Professional University")

            st.markdown("#### Repository")
            st.markdown(
                "[Text_analyticsRecoup on GitHub](https://github.com/niteshdwivedi/Text_analyticsRecoup)"
            )

            nb_path = "Text_Analytics_Pipeline.ipynb"
            if os.path.exists(nb_path):
                with open(nb_path, "rb") as notebook_file:
                    nb_bytes = notebook_file.read()
                st.download_button(
                    "Download Notebook",
                    nb_bytes,
                    file_name="Text_Analytics_Pipeline.ipynb",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

    with tab3:
        st.markdown("#### Evaluation Snapshot")
        metric_cols = st.columns(4)
        for column, (label, value) in zip(metric_cols, TEST_METRICS.items()):
            column.metric(label, f"{value * 100:.2f}%")

        st.markdown("#### Model Setup")
        setup_col1, setup_col2, setup_col3 = st.columns(3)
        setup_col1.metric("Algorithm", "Multinomial Naive Bayes")
        setup_col2.metric("Features", "5000 TF-IDF")
        setup_col3.metric("N-grams", "1-2 grams")

        matrix_col, notes_col = st.columns([1.1, 0.9], gap="large")
        with matrix_col:
            st.markdown("#### Confusion Matrix")
            st.dataframe(CONFUSION_MATRIX, use_container_width=True)

        with notes_col:
            st.markdown("#### Interpretation")
            st.write("Higher diagonal values show the model correctly identifies most positive and negative reviews.")
            st.write("Some mixed reviews still cross into the opposite class, which is expected for short text.")
            st.write("The neutral label in this interface helps soften those borderline cases for demo purposes.")

except FileNotFoundError:
    st.error("Model files were not found. Please run the notebook first so the `.pkl` files are created in `models/`.")
    st.info("Expected files: `models/naive_bayes_model.pkl` and `models/tfidf_vectorizer.pkl`.")
