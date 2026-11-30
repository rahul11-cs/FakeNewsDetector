# fake-news-detector

A clean, Python-only fake news classification project built with **pandas**, **scikit-learn**, **NLTK**, **SQLAlchemy + psycopg2**, **PostgreSQL**, **Streamlit**, and **Plotly**.

## Project Structure

```text
fake-news-detector/
├── app.py                  # Streamlit UI (Classify, Model Comparison, History + Dark/Light toggle)
├── requirements.txt        # Python dependencies
├── .env.example            # Example environment configuration (DATABASE_URL)
├── README.md
├── data/                   # Place Kaggle Fake.csv and True.csv here
├── models/                 # Saved joblib pipelines & evaluation_artifacts.json
└── src/
    ├── preprocess.py       # Leakage-resistant cleaning, lemmatization, and deduplication
    ├── train.py            # Stratified 80/20 training, evaluation, joblib & Postgres persistence
    └── db.py               # SQLAlchemy models & automatic PostgreSQL table creation
```

## Setup Steps

### 1. Start PostgreSQL with Docker

```bash
docker run -d \
  --name fake-news-postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=fake_news_db \
  -p 5432:5432 \
  postgres:15
```

### 2. Configure Environment

Copy `.env.example` to `.env` and adjust `DATABASE_URL` if needed:

```bash
cp .env.example .env
```

Default `.env`:

```env
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/fake_news_db
```

### 3. Install Python Dependencies (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the Kaggle **Fake and Real News** dataset (`Fake.csv` and `True.csv`) and place both files in `data/`:

- `data/Fake.csv` (labeled `1`)
- `data/True.csv` (labeled `0`)

### 5. Train & Evaluate Models

Run the training script to clean/deduplicate articles, train all three TF-IDF `(1, 2)` models (`max_features=5000`) on a stratified 80/20 split, save `joblib` pipelines to `models/`, and write metrics to PostgreSQL (`model_metrics`):

```bash
python src/train.py
```

### 6. Run the Streamlit App

```bash
streamlit run app.py
```

Database tables (`model_metrics` and `predictions`) are created automatically on first run.

## Model Evaluation Results

Results below were recorded from running `python src/train.py` on the Kaggle Fake and Real News dataset after removing `(Reuters)` giveaways, leading location datelines, URLs, punctuation, stopwords, lemmatizing, and deduplicating articles:

- **Unique articles after deduplication:** `38,822` (`Fake = 17,899`, `Real = 20,923`)
- **Stratified 80/20 split:** `31,057` train / `7,765` test

| Model | Accuracy | Precision | Recall | F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.9789 | 0.9830 | 0.9709 | 0.9770 | `[[4125, 60], [104, 3476]]` |
| Multinomial Naive Bayes | 0.9382 | 0.9332 | 0.9327 | 0.9329 | `[[3946, 239], [241, 3339]]` |
| Passive Aggressive Classifier | 0.9857 | 0.9857 | 0.9832 | 0.9845 | `[[4134, 51], [60, 3520]]` |

## Limitations

- **Dataset bias and generalization:** Very high accuracy on this dataset (~94%–99%) largely reflects dataset bias—specifically stylistic, topical, and formatting differences between the two underlying corpora (Reuters wire reporting vs. flagged web outlets from 2015–2017)—even after stripping explicit `(Reuters)` tags, location datelines, and duplicates. As a result, a model trained solely on this dataset may not generalize reliably to other news outlets, modern writing styles, satire, or subtle real-world misinformation.
- **Keyword reliance:** TF-IDF n-gram models capture lexical correlation rather than factual verification against external evidence.
