"""Train, evaluate, and persist fake-news classification pipelines."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

# Allow running directly as `python src/train.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.db import init_db, save_model_metrics
from src.preprocess import load_and_prepare_dataset

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_SPECS = [
    (
        "Logistic Regression",
        "logistic_regression.joblib",
        lambda: LogisticRegression(max_iter=1000, random_state=42),
    ),
    (
        "Multinomial Naive Bayes",
        "multinomial_nb.joblib",
        lambda: MultinomialNB(),
    ),
    (
        "Passive Aggressive Classifier",
        "passive_aggressive.joblib",
        lambda: PassiveAggressiveClassifier(max_iter=1000, random_state=42),
    ),
]


def train_and_evaluate(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> list[dict]:
    """Load dataset, train 3 TF-IDF pipelines, log metrics to Postgres, and save artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    init_db()

    print("Loading and cleaning dataset...")
    df = load_and_prepare_dataset(data_dir)
    total_unique = int(len(df))
    fake_count = int((df["label"] == 1).sum())
    real_count = int((df["label"] == 0).sum())
    print(
        f"Prepared {total_unique:,} unique articles "
        f"(Fake=1: {fake_count:,}, Real=0: {real_count:,})."
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )
    train_size = int(len(X_train))
    test_size = int(len(X_test))
    del df
    gc.collect()

    metrics_rows: list[dict] = []
    confusion_matrices: dict[str, list[list[int]]] = {}

    for model_name, filename, estimator_fn in MODEL_SPECS:
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 2),
                        dtype=np.float32,
                    ),
                ),
                ("clf", estimator_fn()),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        # Save each trained pipeline with joblib.
        joblib.dump(pipeline, models_dir / filename)
        if model_name == "Logistic Regression":
            joblib.dump(pipeline, models_dir / "pipeline.joblib")

        del pipeline
        gc.collect()

        confusion_matrices[model_name] = cm
        row = {
            "model": model_name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        metrics_rows.append(row)
        print(
            f"{model_name:30s} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | F1: {f1:.4f} | CM: {cm}"
        )

    # Persist confusion matrices and split metadata for the Streamlit dashboard.
    metadata_payload = {
        "dataset_total_unique": total_unique,
        "train_size": train_size,
        "test_size": test_size,
        "fake_count": fake_count,
        "real_count": real_count,
        "confusion_matrices": confusion_matrices,
    }
    (models_dir / "evaluation_artifacts.json").write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    # Persist evaluation metrics to PostgreSQL table `model_metrics`.
    save_model_metrics(metrics_rows)
    print("Saved model metrics to PostgreSQL and pipelines to models/.")
    return metrics_rows


if __name__ == "__main__":
    train_and_evaluate()
