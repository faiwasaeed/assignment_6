# NLP Sentiment Analysis Pipeline

A machine learning pipeline for sentiment classification of course reviews using NLP techniques and scikit-learn.

## Overview

This project builds a text classification pipeline that predicts whether a course review is **positive (1)** or **negative (0)**. It uses TF-IDF vectorization combined with Logistic Regression, and includes full preprocessing, evaluation, and model persistence.

## Project Structure

```
├── NLP-pipeline.ipynb   # Main notebook
├── reviews.csv          # Input dataset (100 labelled reviews)
└── model.joblib         # Saved trained pipeline
```

## Dataset

- **File:** `reviews.csv`
- **Columns:** `review_text`, `sentiment`
- **Size:** 100 samples — 50 positive, 50 negative (balanced)
- **Task:** Binary sentiment classification

## Pipeline Steps

### 1. Text Preprocessing
Each review goes through the following steps:
- Lowercase conversion
- URL and noise removal (regex)
- Tokenization (`nltk.word_tokenize`)
- Stopword removal (English stopwords, preserving `"not"`)
- Lemmatization (`WordNetLemmatizer`)

### 2. Feature Extraction
- **TF-IDF Vectorizer** with unigrams and bigrams (`ngram_range=(1,2)`)
- Maximum 500 features

### 3. Classification
- **Logistic Regression** (scikit-learn default settings)

### 4. Evaluation
- 5-fold cross-validation
- Classification report (precision, recall, F1)
- Confusion matrix (visualized with seaborn heatmap)

## Results

| Metric | Score |
|---|---|
| Cross-val Accuracy (mean) | **75%** |
| Cross-val Std Dev | 0.084 |
| Test Accuracy | 60% |

**Classification Report (Test Set):**

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Negative (0) | 0.57 | 0.80 | 0.67 |
| Positive (1) | 0.67 | 0.40 | 0.50 |

**Confusion Matrix:**
```
Predicted →   0    1
Actual 0  [  8    2 ]
Actual 1  [  6    4 ]
```

## Top Predictive Features

**Positive indicators:** `useful`, `easy`, `well`, `explained`, `helped`, `great`, `excellent`, `good course`

**Negative indicators:** `not`, `course not`, `not helpful`, `boring`, `poorly`, `unclear`, `explanation`

## Sample Predictions

```python
pipeline.predict(["great course"])   # → [1] (Positive)
pipeline.predict(["bad course"])     # → [0] (Negative)
pipeline.predict_proba(["great course"])  # → [[0.422, 0.578]]
```

## Requirements

```
nltk
pandas
scikit-learn
seaborn
matplotlib
joblib
```

Install with:

```bash
pip install nltk pandas scikit-learn seaborn matplotlib joblib
```

You also need to download the following NLTK data packages:

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Usage

1. Place your `reviews.csv` file in the project directory with columns `review_text` and `sentiment`.
2. Run all cells in `NLP-pipeline.ipynb` sequentially.
3. The trained pipeline is saved to `model.joblib` for reuse.

To load and use the saved model:

```python
import joblib
pipeline = joblib.load("model.joblib")
pipeline.predict(["your review text here"])
```

## Notes

- The gap between cross-validation accuracy (75%) and test accuracy (60%) suggests some overfitting, likely due to the small dataset size (100 samples).
- The word `"not"` is intentionally kept during stopword removal to preserve negation signals (e.g., *"not helpful"*).
- Bigrams (`ngram_range=(1,2)`) help capture negation patterns like `"course not"` and `"not helpful"`.
