"""
╔══════════════════════════════════════════════════════════════════════╗
║         SentimentScope — Streamlit Prediction Interface             ║
╚══════════════════════════════════════════════════════════════════════╝

Launch: streamlit run app/streamlit_app.py
(Ensure train.py has been run first to generate models/)
"""

import re
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentScope",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #0f1117; color: #e5e7eb; }

    .hero-title {
        font-size: 2.8rem; font-weight: 700; letter-spacing: -0.02em;
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #34d399 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #6b7280; font-size: 1rem; font-weight: 400; margin-bottom: 2rem;
    }
    .badge-positive {
        display: inline-block; background: linear-gradient(135deg, #065f46, #059669);
        color: #ecfdf5; font-size: 1.6rem; font-weight: 700; padding: 0.6rem 1.6rem;
        border-radius: 50px; border: 2px solid #34d399; letter-spacing: 0.05em;
    }
    .badge-negative {
        display: inline-block; background: linear-gradient(135deg, #7f1d1d, #dc2626);
        color: #fef2f2; font-size: 1.6rem; font-weight: 700; padding: 0.6rem 1.6rem;
        border-radius: 50px; border: 2px solid #ef4444; letter-spacing: 0.05em;
    }
    .conf-bar-wrap {
        background: #1f2937; border-radius: 8px; height: 12px; overflow: hidden; margin-top: 0.5rem;
    }
    .conf-bar-fill {
        height: 100%; border-radius: 8px;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        transition: width 0.5s ease;
    }
    .metric-card {
        background: #1a1d27; border: 1px solid #2d3148; border-radius: 12px;
        padding: 1rem 1.2rem; text-align: center;
    }
    .metric-val { font-size: 1.6rem; font-weight: 700; color: #60a5fa; }
    .metric-lbl { font-size: 0.78rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }
    .preprocessed-box {
        background: #111827; border: 1px solid #374151; border-radius: 8px;
        padding: 0.8rem 1rem; font-family: 'Courier New', monospace;
        font-size: 0.85rem; color: #9ca3af; margin-top: 0.5rem;
    }
    .feature-pill {
        display: inline-block; padding: 0.2rem 0.6rem; border-radius: 20px;
        margin: 0.15rem; font-size: 0.78rem; font-weight: 600;
    }
    .pill-pos { background: #064e3b; color: #6ee7b7; border: 1px solid #059669; }
    .pill-neg { background: #450a0a; color: #fca5a5; border: 1px solid #dc2626; }
    .section-header {
        font-size: 0.8rem; font-weight: 700; color: #6b7280;
        text-transform: uppercase; letter-spacing: 0.1em;
        margin-bottom: 0.6rem; padding-bottom: 0.3rem;
        border-bottom: 1px solid #1f2937;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("models/sentiment_pipeline.joblib")
    metadata = joblib.load("models/model_metadata.joblib")
    return pipeline, metadata


# ── NLP Utilities (mirrors train.py) ─────────────────────────────────────────
@st.cache_resource
def load_nlp_tools():
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    for r in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(r, quiet=True)
    SENTIMENT_PRESERVING = {
        "not", "no", "nor", "never", "neither", "none", "nothing", "nowhere",
        "hardly", "barely", "scarcely", "without", "against"
    }
    stops = set(stopwords.words("english")) - SENTIMENT_PRESERVING
    lem   = WordNetLemmatizer()
    return word_tokenize, stops, lem


def preprocess_for_display(text: str, word_tokenize, stops, lem) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stops and len(t) > 1]
    tokens = [lem.lemmatize(t) for t in tokens]
    return " ".join(tokens)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎯 SentimentScope")
    st.markdown("*NLP Text Classification*")
    st.divider()

    try:
        pipeline, meta = load_artifacts()
        model_loaded = True

        st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{meta["accuracy"]*100:.1f}%</div><div class="metric-lbl">Accuracy</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{meta["f1_weighted"]:.3f}</div><div class="metric-lbl">F1 Score</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{meta["cv_mean_f1"]:.3f}</div><div class="metric-lbl">CV Mean F1</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><div class="metric-val">±{meta["cv_std_f1"]:.3f}</div><div class="metric-lbl">CV Std Dev</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Dataset & Pipeline</div>', unsafe_allow_html=True)
        st.markdown(f"- **Train samples**: {meta['train_samples']}")
        st.markdown(f"- **Test samples**: {meta['test_samples']}")
        st.markdown(f"- **Vocabulary**: {meta['vocab_size']:,} features")
        st.markdown(f"- **N-grams**: {meta['tfidf_config']['ngram_range']}")
        st.markdown(f"- **Max features**: {meta['tfidf_config']['max_features']:,}")
        st.markdown(f"- **Sublinear TF**: {meta['tfidf_config']['sublinear_tf']}")

        st.divider()
        st.markdown('<div class="section-header">Top Positive Words</div>', unsafe_allow_html=True)
        pos_pills = " ".join([f'<span class="feature-pill pill-pos">{w}</span>' for w in meta["top_pos_features"][:8]])
        st.markdown(pos_pills, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Top Negative Words</div>', unsafe_allow_html=True)
        neg_pills = " ".join([f'<span class="feature-pill pill-neg">{w}</span>' for w in meta["top_neg_features"][:8]])
        st.markdown(neg_pills, unsafe_allow_html=True)

    except FileNotFoundError:
        model_loaded = False
        st.error("⚠️ Model not found.\nRun `python train.py` first.")

    st.divider()
    st.markdown('<div class="section-header">Technology Stack</div>', unsafe_allow_html=True)
    for item in ["NLTK · spaCy", "TF-IDF Vectorizer", "Logistic Regression", "scikit-learn Pipeline", "joblib serialization"]:
        st.markdown(f"- {item}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-title">SentimentScope</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">End-to-End NLP Text Classification · Logistic Regression + TF-IDF · Streamlit</div>', unsafe_allow_html=True)

if not model_loaded:
    st.warning("Please run `python train.py` to train and save the model, then reload this page.")
    st.stop()

word_tokenize, stops, lem = load_nlp_tools()

tab1, tab2, tab3 = st.tabs(["🔍 Predict", "📊 Evaluation Dashboard", "🧪 Batch Analysis"])

# ─── Tab 1: Single Review Prediction ────────────────────────────────────────
with tab1:
    col_input, col_result = st.columns([1.2, 1], gap="large")

    with col_input:
        st.markdown("#### Enter a Review")

        EXAMPLES = {
            "Select an example...": "",
            "✅ Positive — Strong praise": "The hands-on labs were exceptional. I finally understand gradient descent after implementing it from scratch. Instructor support was outstanding throughout.",
            "✅ Positive — Career impact": "This course gave me the vocabulary and skills to contribute at my ML internship from day one. The project-based curriculum was exactly what I needed.",
            "❌ Negative — Poor pacing": "The instructor moved way too fast through fundamentals. I was constantly lost and the lab sessions were too rushed to actually learn anything.",
            "❌ Negative — Support issues": "Support tickets took over a week for a response. The course materials had errors that were never corrected. Not worth the tuition.",
            "⚖️ Nuanced — Mixed": "The technical content was solid but the career support was practically nonexistent. Reasonable course but not without significant room for improvement.",
        }

        choice = st.selectbox("Quick example:", list(EXAMPLES.keys()))
        review_input = st.text_area(
            "Review text:",
            value=EXAMPLES[choice],
            height=160,
            placeholder="Type or paste a student review here...",
            label_visibility="collapsed"
        )

        predict_btn = st.button("🔍 Analyze Sentiment", use_container_width=True, type="primary")

    with col_result:
        st.markdown("#### Prediction Result")

        if predict_btn and review_input.strip():
            processed = preprocess_for_display(review_input, word_tokenize, stops, lem)
            pred_label = pipeline.predict([processed])[0]
            pred_proba = pipeline.predict_proba([processed])[0]
            confidence = pred_proba[pred_label]

            if pred_label == 1:
                st.markdown('<div class="badge-positive">✅ POSITIVE</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="badge-negative">❌ NEGATIVE</div>', unsafe_allow_html=True)

            st.markdown(f"**Confidence:** `{confidence*100:.1f}%`")
            fill_color = "#22c55e" if pred_label == 1 else "#ef4444"
            st.markdown(
                f'<div class="conf-bar-wrap"><div class="conf-bar-fill" style="width:{confidence*100}%; background:{fill_color};"></div></div>',
                unsafe_allow_html=True
            )
            st.markdown("<br>", unsafe_allow_html=True)

            # Probability breakdown
            st.markdown("**Class Probabilities:**")
            prob_df = pd.DataFrame({
                "Class": ["Negative", "Positive"],
                "Probability": [f"{pred_proba[0]*100:.1f}%", f"{pred_proba[1]*100:.1f}%"]
            })
            st.dataframe(prob_df, hide_index=True, use_container_width=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Preprocessed Input:**")
            st.markdown(f'<div class="preprocessed-box">{processed}</div>', unsafe_allow_html=True)

        elif predict_btn and not review_input.strip():
            st.warning("Please enter a review to analyze.")
        else:
            st.markdown("""
            <div style="background:#1a1d27; border:1px dashed #374151; border-radius:12px; padding:2rem; text-align:center; color:#4b5563;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">🎯</div>
                <div>Enter a review and click <strong style="color:#60a5fa;">Analyze Sentiment</strong></div>
                <div style="font-size:0.8rem; margin-top:0.5rem;">Powered by Logistic Regression + TF-IDF</div>
            </div>
            """, unsafe_allow_html=True)


# ─── Tab 2: Evaluation Dashboard ────────────────────────────────────────────
with tab2:
    try:
        st.image("models/evaluation_dashboard.png", use_container_width=True)
    except FileNotFoundError:
        st.info("Run `python train.py` to generate the evaluation dashboard charts.")

    st.markdown("#### Metrics Summary")
    m_cols = st.columns(5)
    for col, (label, val, fmt) in zip(m_cols, [
        ("Accuracy",    meta["accuracy"],     ".2%"),
        ("Precision",   meta["precision"],    ".4f"),
        ("Recall",      meta["recall"],       ".4f"),
        ("F1 (weighted)",meta["f1_weighted"], ".4f"),
        ("CV Mean F1",  meta["cv_mean_f1"],   ".4f"),
    ]):
        col.metric(label, format(val, fmt))


# ─── Tab 3: Batch Analysis ───────────────────────────────────────────────────
with tab3:
    st.markdown("#### Batch Review Analysis")
    st.markdown("Paste multiple reviews (one per line) to analyze all at once.")

    batch_input = st.text_area(
        "Reviews (one per line):",
        height=200,
        placeholder="The course was excellent and very well-structured.\nInstructor moved too fast, I couldn't follow.\nDecent content but the pacing was inconsistent.",
    )

    if st.button("🔍 Analyze All Reviews", use_container_width=True):
        lines = [l.strip() for l in batch_input.split("\n") if l.strip()]
        if lines:
            results = []
            for review in lines:
                processed = preprocess_for_display(review, word_tokenize, stops, lem)
                pred      = pipeline.predict([processed])[0]
                proba     = pipeline.predict_proba([processed])[0]
                results.append({
                    "Review"      : review[:80] + ("..." if len(review) > 80 else ""),
                    "Sentiment"   : "✅ Positive" if pred == 1 else "❌ Negative",
                    "Confidence"  : f"{proba[pred]*100:.1f}%",
                    "Pos Prob"    : f"{proba[1]*100:.1f}%",
                    "Neg Prob"    : f"{proba[0]*100:.1f}%",
                })
            result_df = pd.DataFrame(results)
            st.dataframe(result_df, hide_index=True, use_container_width=True)

            pos_count = sum(1 for r in results if "Positive" in r["Sentiment"])
            neg_count = len(results) - pos_count
            st.markdown(f"**Summary:** {pos_count} Positive · {neg_count} Negative · {len(results)} Total")
        else:
            st.warning("Please enter at least one review.")
