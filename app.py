"""Streamlit UI for the fake-news-detector project."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.db import (
    get_latest_model_metrics,
    get_recent_predictions,
    init_db,
    log_prediction,
    register_or_get_user,
)
from src.preprocess import BlockedAccessError, clean_text, fetch_article_from_url

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Multinomial Naive Bayes": MODELS_DIR / "multinomial_nb.joblib",
    "Passive Aggressive Classifier": MODELS_DIR / "passive_aggressive.joblib",
}

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
)

if "theme" not in st.session_state:
    st.session_state.theme = "light"


def toggle_theme() -> None:
    """Switch between light and dark UI themes."""
    st.session_state.theme = (
        "dark" if st.session_state.theme == "light" else "light"
    )


def apply_theme_css(theme: str) -> None:
    """Inject clean CSS variables for light and dark modes."""
    if theme == "dark":
        bg = "#0f172a"
        card_bg = "#1e293b"
        text = "#f1f5f9"
        muted = "#94a3b8"
        border = "#334155"
        input_bg = "#0b1220"
    else:
        bg = "#f8fafc"
        card_bg = "#ffffff"
        text = "#0f172a"
        muted = "#475569"
        border = "#e2e8f0"
        input_bg = "#ffffff"

    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-color: {bg};
            color: {text};
        }}
        [data-testid="stHeader"] {{
            background-color: transparent;
        }}
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] p {{
            color: {text};
        }}
        [data-testid="stMetric"] {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
            color: {text} !important;
        }}
        button[kind="secondary"] {{
            background-color: {card_bg} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
        }}
        button[kind="primary"], button[kind="primary"] p, button[kind="primary"] span {{
            color: #ffffff !important;
        }}
        .fnd-subtitle {{
            color: {muted} !important;
            font-size: 0.95rem;
            margin-top: -0.5rem;
            margin-bottom: 1rem;
        }}
        .fnd-card {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            color: {text};
        }}
        .fnd-badge-fake {{
            display: inline-block;
            background-color: #dc2626;
            color: #ffffff !important;
            font-weight: 700;
            padding: 0.25rem 0.75rem;
            border-radius: 6px;
            letter-spacing: 0.04em;
        }}
        .fnd-badge-real {{
            display: inline-block;
            background-color: #16a34a;
            color: #ffffff !important;
            font-weight: 700;
            padding: 0.25rem 0.75rem;
            border-radius: 6px;
            letter-spacing: 0.04em;
        }}
        textarea, input, [data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            color: {text} !important;
            border-color: {border} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def ensure_tables_ready() -> str | None:
    """Create PostgreSQL tables once per app lifecycle; return error text if unavailable."""
    try:
        init_db()
        return None
    except Exception as exc:
        return str(exc)


@st.cache_resource
def load_pipelines() -> dict[str, object]:
    """Load saved scikit-learn pipelines from models/ via joblib."""
    loaded: dict[str, object] = {}
    for name, path in MODEL_FILES.items():
        if path.exists():
            loaded[name] = joblib.load(path)
    if not loaded and (MODELS_DIR / "pipeline.joblib").exists():
        loaded["Logistic Regression"] = joblib.load(MODELS_DIR / "pipeline.joblib")
    return loaded


def load_eval_artifacts() -> dict:
    """Load saved confusion matrices and split metadata if present."""
    artifact_path = MODELS_DIR / "evaluation_artifacts.json"
    if artifact_path.exists():
        return json.loads(artifact_path.read_text(encoding="utf-8"))
    return {}


def predict_with_confidence(pipeline, cleaned_text: str) -> tuple[str, float]:
    """Return ('FAKE'|'REAL', confidence in [0, 1]) for a trained pipeline."""
    pred = int(pipeline.predict([cleaned_text])[0])
    label = "FAKE" if pred == 1 else "REAL"

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned_text])[0]
        confidence = float(np.max(probs))
    elif hasattr(pipeline, "decision_function"):
        score = float(pipeline.decision_function([cleaned_text])[0])
        confidence = 1.0 / (1.0 + math.exp(-abs(score)))
    else:
        confidence = 1.0

    return label, confidence


def extract_top_terms(pipeline, cleaned_text: str, top_n: int = 8) -> pd.DataFrame:
    """Extract top TF-IDF terms influencing the prediction for linear/NB models."""
    vectorizer = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if vectorizer is None or clf is None:
        return pd.DataFrame()

    vec = vectorizer.transform([cleaned_text])
    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return pd.DataFrame()

    feature_names = vectorizer.get_feature_names_out()
    tfidf_vals = vec.toarray()[0]

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        return pd.DataFrame()

    rows = []
    for idx in nonzero_idx:
        contribution = float(tfidf_vals[idx] * weights[idx])
        rows.append(
            {
                "Term": feature_names[idx],
                "Impact": contribution,
                "Direction": "Fake (1)" if contribution > 0 else "Real (0)",
            }
        )

    df_terms = pd.DataFrame(rows)
    df_terms["AbsImpact"] = df_terms["Impact"].abs()
    return (
        df_terms.sort_values("AbsImpact", ascending=False)
        .head(top_n)
        .drop(columns=["AbsImpact"])
    )


# --- Header & Top-Right Theme Toggle ---
is_dark = st.session_state.theme == "dark"
apply_theme_css(st.session_state.theme)
plotly_template = "plotly_dark" if is_dark else "plotly_white"
chart_paper_bg = "rgba(0,0,0,0)"

header_col, toggle_col = st.columns([11, 1])
with header_col:
    st.title("Fake News Detector")
    st.markdown(
        '<p class="fnd-subtitle">TF-IDF + scikit-learn news classifier with leakage-resistant cleaning and PostgreSQL tracking</p>',
        unsafe_allow_html=True,
    )
with toggle_col:
    st.write("")
    theme_symbol = "☀️" if is_dark else "🌙"
    theme_help = "Switch to light mode" if is_dark else "Switch to dark mode"
    st.button(
        theme_symbol,
        key="theme_toggle_btn",
        on_click=toggle_theme,
        help=theme_help,
        use_container_width=True,
    )

db_error = ensure_tables_ready()
if db_error:
    st.warning(
        f"PostgreSQL connection unavailable ({db_error}). "
        "Verify DATABASE_URL in .env and ensure Postgres is running."
    )
elif "session_user" not in st.session_state:
    try:
        if "session_key" not in st.session_state:
            st.session_state.session_key = uuid.uuid4().hex
        st.session_state.session_user = register_or_get_user(
            st.session_state.session_key
        )
    except Exception:
        pass

pipelines = load_pipelines()

tab_classify, tab_compare, tab_history = st.tabs(
    ["Classify", "Model Comparison", "History"]
)

# --- Tab 1: Classify ---
with tab_classify:
    if not pipelines:
        st.info(
            "No trained models found in `models/`. Place `Fake.csv` and `True.csv` in "
            "`data/` and run `python src/train.py` first."
        )
    else:
        col_input, col_settings = st.columns([3, 1])
        with col_settings:
            selected_model = st.selectbox(
                "Model",
                options=list(pipelines.keys()),
                index=0,
            )
            st.caption(
                "Text is automatically stripped of URLs, punctuation, stopwords, "
                "location datelines, and `(Reuters)` giveaways, then lemmatized."
            )

        with col_input:
            input_mode = st.radio(
                "Input Source",
                options=["Paste Article Text", "Paste News URL"],
                horizontal=True,
            )
            article_text = ""
            article_url = ""
            if input_mode == "Paste Article Text":
                article_text = st.text_area(
                    "Paste news headline and/or article text",
                    height=210,
                    placeholder="Paste a news article here to classify it as Fake or Real...",
                )
            else:
                article_url = st.text_input(
                    "Paste news article URL",
                    placeholder="https://www.example.com/news/article",
                )

        if st.button("Classify Article", type="primary"):
            extracted_from_url = False
            resolved_url = ""
            if input_mode == "Paste News URL":
                if not article_url.strip():
                    st.warning("Please paste a news URL before classifying.")
                    article_text = ""
                else:
                    try:
                        with st.spinner("Fetching article content from URL..."):
                            fetched = fetch_article_from_url(article_url)
                        article_text = fetched["text"]
                        resolved_url = fetched["url"]
                        extracted_from_url = True
                    except BlockedAccessError:
                        st.warning(
                            "This website blocks automated access. Please switch to "
                            "'Paste Article Text' above and paste the article content directly."
                        )
                        article_text = ""
                    except Exception as exc:
                        st.error(f"Could not fetch article from URL: {exc}")
                        article_text = ""
            elif not article_text.strip():
                st.warning("Please paste some article text before classifying.")

            if article_text.strip():
                cleaned = clean_text(article_text)
                if not cleaned:
                    st.warning(
                        "No meaningful words remained after removing URLs, stopwords, "
                        "and source giveaways. Please enter a longer article."
                    )
                else:
                    pipeline = pipelines[selected_model]
                    label, confidence = predict_with_confidence(pipeline, cleaned)

                    stored_text = (
                        f"[{resolved_url}] {article_text.strip()}"
                        if extracted_from_url
                        else article_text.strip()
                    )
                    if not db_error:
                        try:
                            log_prediction(
                                text=stored_text,
                                label=label,
                                confidence=confidence,
                                model=selected_model,
                            )
                        except Exception as exc:
                            st.warning(f"Classified, but failed to log to Postgres: {exc}")

                    badge_class = "fnd-badge-fake" if label == "FAKE" else "fnd-badge-real"
                    st.markdown(
                        f'<div class="fnd-card">'
                        f'<span class="{badge_class}">{label}</span> &nbsp; '
                        f'<strong>Confidence:</strong> {confidence * 100:.2f}% &nbsp;|&nbsp; '
                        f'<strong>Model:</strong> {selected_model} &nbsp;|&nbsp; '
                        f'<strong>Cleaned Tokens:</strong> {len(cleaned.split())}'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    # Insight chart: top contributing terms for the pasted article.
                    top_terms_df = extract_top_terms(pipeline, cleaned)
                    if not top_terms_df.empty:
                        fig_terms = px.bar(
                            top_terms_df.sort_values("Impact"),
                            x="Impact",
                            y="Term",
                            color="Direction",
                            orientation="h",
                            title="Top Influential N-Grams in This Article",
                            color_discrete_map={
                                "Fake (1)": "#dc2626",
                                "Real (0)": "#16a34a",
                            },
                            template=plotly_template,
                        )
                        fig_terms.update_layout(
                            height=320,
                            paper_bgcolor=chart_paper_bg,
                            plot_bgcolor=chart_paper_bg,
                            margin=dict(l=10, r=10, t=40, b=10),
                        )
                        st.plotly_chart(fig_terms, use_container_width=True)

                    if extracted_from_url:
                        with st.expander("Fetched Article Text"):
                            st.caption(f"Source: {resolved_url}")
                            st.write(article_text)

                    with st.expander("Cleaned Text Preview"):
                        st.write(cleaned)

# --- Tab 2: Model Comparison ---
with tab_compare:
    metrics_rows = [] if db_error else get_latest_model_metrics()
    eval_artifacts = load_eval_artifacts()

    if not metrics_rows:
        st.info(
            "No evaluation metrics found in PostgreSQL `model_metrics`. "
            "Run `python src/train.py` to train models and record metrics."
        )
    else:
        metrics_df = pd.DataFrame(metrics_rows)
        best_row = metrics_df.sort_values("f1", ascending=False).iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top Model (F1)", best_row["model"])
        m2.metric("Best F1 Score", f"{best_row['f1']:.4f}")
        m3.metric(
            "Unique Articles",
            f"{eval_artifacts.get('dataset_total_unique', 'N/A'):,}"
            if isinstance(eval_artifacts.get("dataset_total_unique"), int)
            else "N/A",
        )
        m4.metric(
            "Test Split (20%)",
            f"{eval_artifacts.get('test_size', 'N/A'):,}"
            if isinstance(eval_artifacts.get("test_size"), int)
            else "N/A",
        )

        st.subheader("Evaluation Metrics Table (PostgreSQL: `model_metrics`)")
        display_df = metrics_df[["model", "accuracy", "precision", "recall", "f1", "created_at"]].copy()
        display_df.columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "Trained At"]
        for col in ["Accuracy", "Precision", "Recall", "F1"]:
            display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        melted = metrics_df.melt(
            id_vars="model",
            value_vars=["accuracy", "precision", "recall", "f1"],
            var_name="Metric",
            value_name="Score",
        )
        melted["Metric"] = melted["Metric"].str.upper()
        fig_comp = px.bar(
            melted,
            x="model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Model Performance Comparison",
            template=plotly_template,
        )
        fig_comp.update_layout(
            yaxis_range=[max(0.0, float(melted["Score"].min()) - 0.05), 1.01],
            paper_bgcolor=chart_paper_bg,
            plot_bgcolor=chart_paper_bg,
            xaxis_title="",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        cms = eval_artifacts.get("confusion_matrices", {})
        if cms:
            st.subheader("Confusion Matrices (Test Set)")
            cm_cols = st.columns(len(cms))
            for col, (model_name, cm) in zip(cm_cols, cms.items()):
                with col:
                    fig_cm = go.Figure(
                        data=go.Heatmap(
                            z=cm,
                            x=["Pred Real (0)", "Pred Fake (1)"],
                            y=["Actual Real (0)", "Actual Fake (1)"],
                            text=cm,
                            texttemplate="%{text}",
                            colorscale="Blues",
                            showscale=False,
                        )
                    )
                    fig_cm.update_layout(
                        title=model_name,
                        height=300,
                        template=plotly_template,
                        paper_bgcolor=chart_paper_bg,
                        plot_bgcolor=chart_paper_bg,
                        margin=dict(l=10, r=10, t=45, b=10),
                    )
                    fig_cm.update_yaxes(autorange="reversed")
                    st.plotly_chart(fig_cm, use_container_width=True)

# --- Tab 3: History ---
with tab_history:
    if db_error:
        st.info("Connect PostgreSQL in `.env` to view logged prediction history.")
    else:
        history_rows = get_recent_predictions(limit=100)
        if not history_rows:
            st.info("No predictions logged yet. Classify an article in the Classify tab.")
        else:
            hist_df = pd.DataFrame(history_rows)
            fake_n = int((hist_df["label"] == "FAKE").sum())
            real_n = int((hist_df["label"] == "REAL").sum())
            avg_conf = float(hist_df["confidence"].mean()) * 100

            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Recent Predictions", len(hist_df))
            h2.metric("Predicted Fake", fake_n)
            h3.metric("Predicted Real", real_n)
            h4.metric("Avg Confidence", f"{avg_conf:.1f}%")

            col_chart, col_table = st.columns([1, 2])
            with col_chart:
                counts_df = hist_df["label"].value_counts().reset_index()
                counts_df.columns = ["Label", "Count"]
                fig_hist = px.pie(
                    counts_df,
                    names="Label",
                    values="Count",
                    hole=0.45,
                    title="Logged Predictions Breakdown",
                    color="Label",
                    color_discrete_map={"FAKE": "#dc2626", "REAL": "#16a34a"},
                    template=plotly_template,
                )
                fig_hist.update_layout(
                    height=320,
                    paper_bgcolor=chart_paper_bg,
                    plot_bgcolor=chart_paper_bg,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            with col_table:
                table_df = hist_df.copy()
                table_df["text"] = table_df["text"].apply(
                    lambda t: (t[:110] + "...") if len(t) > 110 else t
                )
                table_df["confidence"] = table_df["confidence"].map(
                    lambda c: f"{c * 100:.2f}%"
                )
                table_df = table_df[
                    ["id", "label", "confidence", "model", "text", "created_at"]
                ]
                table_df.columns = [
                    "ID",
                    "Label",
                    "Confidence",
                    "Model",
                    "Text Snippet",
                    "Timestamp",
                ]
                st.dataframe(table_df, use_container_width=True, hide_index=True)
