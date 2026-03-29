"""
╔══════════════════════════════════════════════════════════════════════╗
║           SentimentScope — Complete NLP Training Pipeline           ║
║      End-to-End Text Classification with Logistic Regression        ║
╚══════════════════════════════════════════════════════════════════════╝

Phase 1: Dataset Loading & Exploration
Phase 2: NLP Preprocessing Pipeline
Phase 3: Model Training, Cross-Validation & Evaluation
Phase 4: Model Serialization

Run this script once to train and save the model.
Then launch: streamlit run app/streamlit_app.py
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib

from collections import Counter

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ─── Download NLTK Resources ────────────────────────────────────────────────
print("=" * 65)
print("  SentimentScope — Downloading NLTK Resources")
print("=" * 65)
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger"]:
    nltk.download(resource, quiet=True)
print("  ✓ All NLTK resources ready\n")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1: DATASET LOADING & EXPLORATION
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  PHASE 1 — Dataset Loading & Exploration")
print("=" * 65)

DATA_PATH = "student_reviews.csv"
df = pd.read_csv(DATA_PATH)

print(f"\n  Dataset Shape    : {df.shape[0]} reviews × {df.shape[1]} columns")
print(f"  Columns          : {list(df.columns)}")
print(f"  Missing Values   : {df.isnull().sum().sum()}")
print(f"  Duplicate Rows   : {df.duplicated().sum()}")

# Class distribution
pos_count = (df["sentiment"] == 1).sum()
neg_count = (df["sentiment"] == 0).sum()
print(f"\n  Class Distribution:")
print(f"    Positive (1)   : {pos_count} reviews ({pos_count/len(df)*100:.1f}%)")
print(f"    Negative (0)   : {neg_count} reviews ({neg_count/len(df)*100:.1f}%)")

# Review length stats
df["review_length"] = df["review_text"].apply(lambda x: len(x.split()))
print(f"\n  Review Length Stats (words):")
print(f"    Min            : {df['review_length'].min()}")
print(f"    Max            : {df['review_length'].max()}")
print(f"    Mean           : {df['review_length'].mean():.1f}")
print(f"    Median         : {df['review_length'].median():.1f}")

print("\n  Sample Reviews:")
for _, row in df.sample(3, random_state=42).iterrows():
    label = "POS" if row["sentiment"] == 1 else "NEG"
    print(f"    [{label}] {row['review_text'][:80]}...")

print("\n  ✓ Phase 1 Complete\n")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2: NLP TEXT PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  PHASE 2 — NLP Text Preprocessing Pipeline")
print("=" * 65)

# Initialize tools
stop_words = set(stopwords.words("english"))
# Preserve sentiment-bearing negations
SENTIMENT_PRESERVING = {"not", "no", "nor", "never", "neither", "none", "nothing", "nowhere",
                         "hardly", "barely", "scarcely", "without", "against"}
stop_words -= SENTIMENT_PRESERVING

porter  = PorterStemmer()
snowball = SnowballStemmer("english")
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Step 1: Lowercasing + noise removal."""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # URLs
    text = re.sub(r"\S+@\S+", " ", text)           # Emails
    text = re.sub(r"[^a-z\s]", " ", text)          # Special chars / punctuation
    text = re.sub(r"\s+", " ", text).strip()        # Extra whitespace
    return text


def tokenize(text: str) -> list:
    """Step 2: Linguistic tokenization via NLTK."""
    return word_tokenize(text)


def remove_stopwords(tokens: list) -> list:
    """Step 3: Remove stopwords while preserving negations."""
    return [t for t in tokens if t not in stop_words and len(t) > 1]


def stem_tokens(tokens: list, stemmer="porter") -> list:
    """Step 4a: Stemming comparison."""
    if stemmer == "porter":
        return [porter.stem(t) for t in tokens]
    return [snowball.stem(t) for t in tokens]


def lemmatize_tokens(tokens: list) -> list:
    """Step 4b: Lemmatization (preferred — preserves meaning)."""
    return [lemmatizer.lemmatize(t) for t in tokens]


def full_preprocess(text: str) -> str:
    """Full pipeline: clean → tokenize → remove stopwords → lemmatize."""
    text   = clean_text(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)


# Demonstrate pipeline step-by-step on a sample
DEMO_TEXT = "The course was NOT well-structured! Instructor moved too fast, leaving many confused."
print(f"\n  Demo Text         : {DEMO_TEXT}")
print(f"  After Cleaning    : {clean_text(DEMO_TEXT)}")
cleaned = clean_text(DEMO_TEXT)
tokens  = tokenize(cleaned)
print(f"  After Tokenize    : {tokens}")
no_stops = remove_stopwords(tokens)
print(f"  After Stopwords   : {no_stops}")
porter_stemmed   = stem_tokens(no_stops, "porter")
snowball_stemmed = stem_tokens(no_stops, "snowball")
lemmatized       = lemmatize_tokens(no_stops)
print(f"  Porter Stemming   : {porter_stemmed}")
print(f"  Snowball Stemming : {snowball_stemmed}")
print(f"  Lemmatization     : {lemmatized}  ← preferred (preserves meaning)")

# Apply full pipeline to dataset
print("\n  Applying preprocessing pipeline to all reviews...")
df["processed_text"] = df["review_text"].apply(full_preprocess)

# Vocabulary stats
all_tokens = " ".join(df["processed_text"]).split()
vocab = set(all_tokens)
token_freq = Counter(all_tokens)
print("\n  Preprocessing Results:")
print(f"    Vocabulary Size : {len(vocab):,} unique tokens")
print(f"    Total Tokens    : {len(all_tokens):,}")
print(f"    Top 10 Tokens   : {[w for w, _ in token_freq.most_common(10)]}")

print("\n  ✓ Phase 2 Complete\n")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3: MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  PHASE 3 — Model Training & Evaluation")
print("=" * 65)

X = df["processed_text"]
y = df["sentiment"]

# Step 6: Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n  Train Set: {len(X_train)} samples | Test Set: {len(X_test)} samples")
print(f"  Train Pos/Neg: {y_train.sum()}/{(y_train==0).sum()} | "
      f"Test Pos/Neg: {y_test.sum()}/{(y_test==0).sum()}")

# Step 7: Build scikit-learn Pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),      # unigrams + bigrams
        max_features=5000,       # vocabulary cap
        min_df=2,                # must appear in ≥2 docs
        max_df=0.95,             # ignore near-universal terms
        sublinear_tf=True,       # log-scale TF (reduces dominance of high-freq terms)
        strip_accents="unicode",
        analyzer="word"
    )),
    ("clf", LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42
    ))
])

# Step 8: Stratified K-Fold Cross-Validation
print("\n  Running 5-Fold Stratified Cross-Validation on train set...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_weighted")
print(f"  CV F1 Scores      : {[f'{s:.4f}' for s in cv_scores]}")
print(f"  Mean F1           : {cv_scores.mean():.4f}")
print(f"  Std Dev           : {cv_scores.std():.4f}")

# Step 9: Train final model & evaluate
pipeline.fit(X_train, y_train)
y_pred      = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted")
rec  = recall_score(y_test, y_pred, average="weighted")
f1   = f1_score(y_test, y_pred, average="weighted")

print("\n  ── Test Set Evaluation ──────────────────────────────────")
print(f"  Accuracy          : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Precision (wtd)   : {prec:.4f}")
print(f"  Recall (wtd)      : {rec:.4f}")
print(f"  F1-Score (wtd)    : {f1:.4f}")
print("\n  Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

# Step 10: Feature importance — top words per class
print("  ── Top Predictive Features ──────────────────────────────")
feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()
coefs = pipeline.named_steps["clf"].coef_[0]

top_pos_idx = np.argsort(coefs)[-15:][::-1]
top_neg_idx = np.argsort(coefs)[:15]

print(f"\n  Top POSITIVE words: {[feature_names[i] for i in top_pos_idx]}")
print(f"  Top NEGATIVE words: {[feature_names[i] for i in top_neg_idx]}")

# ── Visualizations ──────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor("#0f1117")
for ax in axes:
    ax.set_facecolor("#1a1d27")

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
            ax=axes[0], linewidths=0.5, linecolor="#2d3148",
            annot_kws={"size": 14, "weight": "bold", "color": "white"})
axes[0].set_title("Confusion Matrix", color="white", pad=12, fontsize=13, fontweight="bold")
axes[0].set_xlabel("Predicted", color="#9ca3af")
axes[0].set_ylabel("Actual", color="#9ca3af")
axes[0].tick_params(colors="#9ca3af")

# 2. Top features bar chart
top_n = 10
top_pos_w = coefs[np.argsort(coefs)[-top_n:][::-1]]
top_pos_n = feature_names[np.argsort(coefs)[-top_n:][::-1]]
top_neg_w = coefs[np.argsort(coefs)[:top_n]]
top_neg_n = feature_names[np.argsort(coefs)[:top_n]]

all_f = list(top_neg_n) + list(top_pos_n)
all_w = list(top_neg_w) + list(top_pos_w)
colors = ["#ef4444" if w < 0 else "#22c55e" for w in all_w]
y_pos = range(len(all_f))
axes[1].barh(y_pos, all_w, color=colors, alpha=0.85, height=0.7)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(all_f, color="white", fontsize=8)
axes[1].set_xlabel("Logistic Regression Coefficient", color="#9ca3af")
axes[1].set_title("Top Feature Weights", color="white", pad=12, fontsize=13, fontweight="bold")
axes[1].axvline(0, color="#4b5563", linewidth=1)
axes[1].tick_params(colors="#9ca3af")
green_patch = mpatches.Patch(color="#22c55e", label="→ Positive")
red_patch   = mpatches.Patch(color="#ef4444", label="→ Negative")
axes[1].legend(handles=[green_patch, red_patch], facecolor="#1a1d27",
               labelcolor="white", fontsize=8)

# 3. CV Score distribution
fold_ids = [f"Fold {i+1}" for i in range(len(cv_scores))]
bar_colors = ["#22c55e" if s >= cv_scores.mean() else "#f59e0b" for s in cv_scores]
axes[2].bar(fold_ids, cv_scores, color=bar_colors, alpha=0.85, width=0.5)
axes[2].axhline(cv_scores.mean(), color="#60a5fa", linewidth=2, linestyle="--",
                label=f"Mean = {cv_scores.mean():.3f}")
axes[2].set_title("5-Fold CV F1 Scores", color="white", pad=12, fontsize=13, fontweight="bold")
axes[2].set_xlabel("Fold", color="#9ca3af")
axes[2].set_ylabel("F1 Score", color="#9ca3af")
axes[2].set_ylim(0.5, 1.05)
axes[2].tick_params(colors="#9ca3af")
axes[2].legend(facecolor="#1a1d27", labelcolor="white", fontsize=9)

plt.suptitle("SentimentScope — Model Evaluation Dashboard",
             color="white", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("models/evaluation_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
print("\n  ✓ Saved evaluation_dashboard.png")

# Step 11: Save model
MODEL_PATH = "models/sentiment_pipeline.joblib"
META_PATH  = "models/model_metadata.joblib"

joblib.dump(pipeline, MODEL_PATH)

metadata = {
    "accuracy"       : float(acc),
    "precision"      : float(prec),
    "recall"         : float(rec),
    "f1_weighted"    : float(f1),
    "cv_mean_f1"     : float(cv_scores.mean()),
    "cv_std_f1"      : float(cv_scores.std()),
    "train_samples"  : len(X_train),
    "test_samples"   : len(X_test),
    "vocab_size"     : len(feature_names),
    "top_pos_features": [feature_names[i] for i in top_pos_idx[:10]],
    "top_neg_features": [feature_names[i] for i in top_neg_idx[:10]],
    "tfidf_config"   : {
        "ngram_range": "(1,2)",
        "max_features": 5000,
        "sublinear_tf": True
    }
}
joblib.dump(metadata, META_PATH)

print(f"  ✓ Pipeline saved  → {MODEL_PATH}")
print(f"  ✓ Metadata saved  → {META_PATH}")
print("\n  ✓ Phase 3 Complete\n")

print("=" * 65)
print("  🎉  SentimentScope training complete!")
print(f"     Final Accuracy : {acc*100:.2f}%")
print(f"     Final F1       : {f1:.4f}")
print("     Next step: streamlit run app/streamlit_app.py")
print("=" * 65)
