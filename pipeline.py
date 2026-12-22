"""News article processing pipeline.

Implements four stages:
  (I)   Extract — fetch unprocessed articles from Postgres (delta detection)
  (II)  Preprocess — clean text using the same TextCleaner as training
  (III) Apply models — BERTopic topic classification + spaCy entity extraction
  (IV)  Store — persist results to Postgres and log metrics to MLflow

Run directly:   python pipeline.py
Re-log metrics: python pipeline.py --log-only
Via Airflow:    dags/pipeline_dag.py
"""

import os
import json
import logging
from collections import Counter
from datetime import datetime

import mlflow
import spacy
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text

from news_pipeline.preprocessing.cleaner import (
    clean_article, TextCleaner, CleanerConfig
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s — %(message)s')
log = logging.getLogger(__name__)

# One instance shared across all calls — same config as the training notebook
_cleaner = TextCleaner(CleanerConfig(min_words=20, max_words=1500))

MLFLOW_URI = os.environ.get('MLFLOW_TRACKING_URI', 'http://localhost:5000')


def get_engine():
    # Host differs depending on whether this runs locally or inside Docker
    host = os.environ.get('POSTGRES_HOST', 'localhost')
    port = os.environ.get('POSTGRES_PORT', '5432')
    url = (
        f"postgresql://{os.environ['POSTGRES_USER']}:"
        f"{os.environ['POSTGRES_PASSWORD']}@{host}:{port}/"
        f"{os.environ['POSTGRES_DB']}"
    )
    return create_engine(url)


def extract_articles(engine, batch_size=100):
    """Read unprocessed articles from Postgres.
    Only fetches rows where processed_at is NULL — delta detection."""
    query = text("""
        SELECT id, title, content
        FROM articles
        WHERE processed_at IS NULL
        LIMIT :batch_size
    """)
    with engine.connect() as conn:
        result = conn.execute(query, {"batch_size": batch_size})
        rows = result.fetchall()
    log.info(f"Fetched {len(rows):,} unprocessed articles")
    return rows


def clean_text(title, content):
    """Clean article text using the shared TextCleaner module.
    Same cleaner used in the notebook — prevents training-serving skew."""
    return clean_article(title, content, _cleaner)


def load_topic_model():
    """Look up the model path from MLflow, then load the BERTopic model from disk.

    BERTopic isn't compatible with mlflow.sklearn.log_model, so the model binary
    lives on disk and its path is stored as a param in the 'bertopic_production' run.
    Falls back to the default path if MLflow isn't reachable.
    """
    model_path = 'data/processed/models/bertopic_model'

    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_URI)
        exp = client.get_experiment_by_name("news_topic_modeling")
        if exp:
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                order_by=["start_time DESC"],
                max_results=20,
            )
            for run in runs:
                if (run.info.run_name == 'bertopic_production'
                        and 'model_path' in run.data.params):
                    model_path = run.data.params['model_path']
                    log.info(f"Model path from MLflow: {model_path}")
                    break
    except Exception as e:
        log.warning(f"MLflow unreachable ({e}) — using default model path")

    log.info("Loading topic model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    model = BERTopic.load(model_path, embedding_model=embedding_model)
    log.info("Topic model loaded")
    return model


def load_topic_labels():
    """Load topic ID to label mapping saved during experimentation."""
    with open('data/processed/models/topic_labels.json') as f:
        return json.load(f)


def load_broad_categories():
    """Load topic label to broad category mapping."""
    with open('data/processed/models/broad_categories.json') as f:
        return json.load(f)


def load_model_params():
    """Load model params saved during training."""
    with open('data/processed/models/model_params.json') as f:
        return json.load(f)


def categorize(topic_model, topic_labels, broad_categories, texts, confidence_threshold=0.30):
    """Run topic model on cleaned texts.
    Returns topic IDs, specific labels, and broad category labels.
    Applies confidence threshold — low confidence articles go to General News."""
    topics, probs = topic_model.transform(texts)

    labels = []
    broad = []
    for topic_id, prob in zip(topics, probs):
        prob_score = float(prob) if not hasattr(prob, '__len__') else float(max(prob))
        if prob_score < confidence_threshold:
            labels.append('General News')
            broad.append('General')
        else:
            label = topic_labels.get(str(topic_id), 'General News')
            labels.append(label)
            broad.append(broad_categories.get(label, 'General'))

    return topics, labels, broad

# Lazy — first call loads en_core_web_sm, reused for every article after that
_nlp = None

def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load('en_core_web_sm')
        _nlp.max_length = 2000000
    return _nlp

def extract_entities(contents):
    """NER on the original (not cleaned) content — preserves caps spaCy needs for PERSON."""
    nlp = get_nlp()
    results = []
    for text in contents:
        doc = nlp(str(text))
        entities = [
            (ent.text.strip(), ent.label_)
            for ent in doc.ents
            if ent.label_ in ('PERSON', 'ORG', 'GPE')
            and len(ent.text.strip()) > 1
            and '@' not in ent.text # filter out masking artifacts
        ]
        results.append(entities)
    return results


def save_results(engine, article_ids, topic_ids, topic_labels,
                 broad_categories, entities):
    """Write classification and NER results to Postgres."""
    now = datetime.utcnow()

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS results (
                id             SERIAL PRIMARY KEY,
                article_id     INTEGER REFERENCES articles(id),
                topic_id       INTEGER,
                topic_label    TEXT,
                broad_category TEXT,
                entities       JSONB,
                processed_at   TIMESTAMP
            )
        """))

        for article_id, topic_id, label, broad, ents in zip(
            article_ids, topic_ids, topic_labels, broad_categories, entities
        ):
            conn.execute(text("""
                INSERT INTO results
                    (article_id, topic_id, topic_label, broad_category,
                    entities, processed_at)
                VALUES
                    (:article_id, :topic_id, :topic_label, :broad_category,
                    CAST(:entities AS jsonb), :processed_at)
            """), {
                "article_id":     article_id,
                "topic_id":       int(topic_id),
                "topic_label":    label,
                "broad_category": broad,
                "entities":       json.dumps(
                    [{"text": t, "type": l} for t, l in ents]
                ),
                "processed_at":   now,
            })

        for article_id in article_ids:
            conn.execute(text("""
                UPDATE articles SET processed_at = :now WHERE id = :id
            """), {"now": now, "id": article_id})

    log.info(f"Saved results for {len(article_ids):,} articles")


def log_metrics(topic_labels, broad_categories):
    """Log per-topic and per-category counts to MLflow — lets you spot distribution shifts over time."""

    topic_counts = Counter(topic_labels)
    broad_counts = Counter(broad_categories)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("news_topic_modeling")
    with mlflow.start_run(run_name="pipeline_run"):
        mlflow.log_metric("articles_processed", len(topic_labels))
        for label, count in topic_counts.items():
            # MLflow rejects commas and apostrophes in metric names
            safe = label.replace(' ', '_').replace('&', 'and').replace(',', '').replace("'", '')[:50]
            mlflow.log_metric(f"topic_{safe}", count)
        for broad, count in broad_counts.items():
            safe = broad.replace(' ', '_').replace('&', 'and').replace(',', '').replace("'", '')[:50]
            mlflow.log_metric(f"broad_{safe}", count)

    log.info("Metrics logged to MLflow")


def run():
    """Run the full pipeline — extract, clean, classify, extract entities, save."""
    log.info("Pipeline starting...")

    engine = get_engine()
    rows   = extract_articles(engine)

    if not rows:
        log.info("No unprocessed articles — nothing to do")
        return

    article_ids = [r[0] for r in rows]
    titles      = [r[1] for r in rows]
    contents    = [r[2] for r in rows]

    log.info("Cleaning text")
    cleaned = [clean_text(t, c) for t, c in zip(titles, contents)]

    topic_model      = load_topic_model()
    topic_labels_map = load_topic_labels()
    broad_cats_map   = load_broad_categories()
    model_params     = load_model_params()

    log.info("Classifying topics")
    topic_ids, labels, broad = categorize(
        topic_model, topic_labels_map, broad_cats_map, cleaned,
        confidence_threshold=model_params.get('confidence_threshold', 0.30)
    )

    log.info("Extracting entities")
    entities = extract_entities(contents)

    save_results(engine, article_ids, topic_ids, labels, broad, entities)
    log_metrics(labels, broad)

    log.info(f"Pipeline complete — {len(article_ids):,} articles processed")


def log_recent_metrics(engine):
    """Re-log metrics for the most recent pipeline batch without re-running the models.

    Useful when MLflow was temporarily down and the pipeline succeeded but metrics
    weren't recorded. Reads the latest processed_at timestamp and counts results from
    that batch.
    """
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT topic_label, broad_category
            FROM results
            WHERE processed_at = (SELECT MAX(processed_at) FROM results)
        """))
        rows = result.fetchall()

    if not rows:
        log.info("No results found — nothing to log")
        return

    labels = [r[0] for r in rows]
    broad  = [r[1] for r in rows]
    log_metrics(labels, broad)
    log.info(f"Re-logged metrics for {len(labels):,} articles from last batch")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--log-only', action='store_true',
        help='Re-log MLflow metrics for the last batch without rerunning models'
    )
    args = parser.parse_args()

    if args.log_only:
        log_recent_metrics(get_engine())
    else:
        run()
