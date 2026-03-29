# 🎯 SentimentScope
### End-to-End NLP Text Classification with Logistic Regression

> Complete traditional ML pipeline: raw reviews → preprocessing → TF-IDF → Logistic Regression → Streamlit deployment

---

## 📁 Project Structure

```
sentimentscope/
├── data/
│   └── student_reviews.csv        # 110 labeled reviews (balanced pos/neg)
├── models/
│   ├── sentiment_pipeline.joblib  # Trained Pipeline (TF-IDF + LogReg)
│   ├── model_metadata.joblib      # Metrics, features, config
│   └── evaluation_dashboard.png  # Confusion matrix + feature importance charts
├── app/
│   └── streamlit_app.py           # Prediction web interface
├── train.py                       # Full training pipeline (Phases 1–3)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download spaCy model (optional, NLTK used by default)
python -m spacy download en_core_web_sm

# 3. Train the model (creates models/ artifacts)
python train.py

# 4. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

---

## 📋 Phase Overview

### Phase 1 — Dataset Creation
- **110 reviews** of AI/ML course feedback (balanced ~55/55 pos/neg)
- Covers: teaching quality, pacing, labs, career support, technical depth
- Includes nuanced, borderline, and mixed-signal reviews (not trivially obvious)
- Format: `data/student_reviews.csv` with `review_text` and `sentiment` columns

### Phase 2 — NLP Preprocessing Pipeline
| Step | Method | Detail |
|------|--------|--------|
| Cleaning | Regex | Lowercase, strip HTML/URLs/special chars |
| Tokenization | NLTK `word_tokenize` | Linguistic tokenization |
| Stopword Removal | NLTK corpus | Preserves negations (not, never, no, etc.) |
| Stemming | Porter + Snowball | Both implemented for comparison |
| Lemmatization | WordNet Lemmatizer | **Used in final pipeline** (preserves meaning) |

### Phase 3 — Model Training & Evaluation
- **TF-IDF Vectorizer**: unigrams + bigrams, 5,000 max features, sublinear TF scaling
- **scikit-learn Pipeline**: vectorizer + classifier in one serializable unit
- **5-Fold Stratified CV**: mean + std dev reported
- **Metrics**: accuracy, precision, recall, F1 (per-class + weighted), confusion matrix
- **Feature Inspection**: top positive/negative logistic regression coefficients

### Phase 4 — Streamlit Deployment
- Real-time single-review prediction with confidence scores
- Preprocessing preview (shows cleaned input)
- Batch mode (analyze many reviews at once)
- Model info sidebar with metrics and top features

---

## 🔑 Key Design Decisions

**Why lemmatization over stemming?**
Stemming is faster but crude (`running` → `run`, `studies` → `studi`). Lemmatization uses
vocabulary lookup (`studies` → `study`) and preserves actual words — better for TF-IDF
which uses word form as the feature key.

**Why preserve negations in stopwords?**
"not good" and "good" have opposite sentiment. Standard NLTK stopwords include "not" —
removing it would destroy signal. We explicitly exclude negation words from removal.

**Why `sublinear_tf=True` in TF-IDF?**
Raw TF means a word appearing 10× gets 10× the weight of a word appearing once.
Sublinear scaling uses `1 + log(tf)`, which dampens this effect and typically improves
classification on short texts.

**Why `class_weight='balanced'` in LogisticRegression?**
Our dataset is near-balanced, but this makes the model robust if deployed on datasets
with different distributions — it upweights the minority class automatically.

**Why joblib over pickle?**
joblib handles large NumPy arrays (like TF-IDF matrices) more efficiently than pickle.
The saved `.joblib` file contains the **entire Pipeline** — load it once, call `.predict()`.

---

## 📊 Expected Results

| Metric | Expected Range |
|--------|---------------|
| Accuracy | 75–88% |
| CV F1 Mean | 0.72–0.85 |
| Vocabulary | ~1,500–3,000 features |

*Range varies with random splits. Small datasets are inherently variable.*

---

## 💼 Portfolio Description

> Built an end-to-end NLP sentiment classifier for AI course student reviews. Created a 110-review labeled dataset with balanced binary labels, implemented the complete preprocessing pipeline (tokenization, negation-preserving stopword removal, stemmatization/lemmatization, TF-IDF with unigram+bigram n-grams), trained a Logistic Regression classifier via scikit-learn Pipeline, and deployed a real-time Streamlit interface with confidence scores, preprocessing preview, and batch analysis. Achieved ~80%+ accuracy on a 20% holdout with 5-fold stratified cross-validation. Model artifacts serialized with joblib for production reuse.

---

## 🛠 Technology Stack

| Component | Tool |
|-----------|------|
| NLP Libraries | NLTK (tokenization, stopwords, stemming, lemmatization) |
| Vectorization | TF-IDF with n-grams (scikit-learn) |
| ML Framework | scikit-learn Pipeline + LogisticRegression |
| Serialization | joblib |
| Visualization | Matplotlib + Seaborn |
| Deployment | Streamlit |
| Data Format | CSV |
