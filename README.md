# News Topic Pipeline

End-to-end NLP system for news article categorization and entity extraction.

An independent project (2026) that I designed and built on my own.

---

## What it does

Given a corpus of unlabeled news articles, the system:

1. Discovers topic categories from the data using BERTopic (unsupervised)
2. Extracts named entities — people, organizations, locations — from each article
3. Persists both topic labels and entities to a queryable PostgreSQL database
4. Runs automatically on a schedule, processing only articles not yet seen

---

## Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Training — notebooks/01_train.ipynb (one-time)"]
        TSV_TRAIN[/"train.tsv · 89,928 articles"/] --> CLN1["TextCleaner\nsrc/news_pipeline/preprocessing/cleaner.py"]
        CLN1 --> BT["BERTopic.fit_transform()\n5-phase hyperparameter tuning"]
        BT --> ARTIFACTS[("data/processed/models/\nbertopic_model · topic_labels.json\nbroad_categories.json · model_params.json")]
    end

    ARTIFACTS -->|"register_model.py (once)"| MLFLOW

    subgraph DOCKER["Docker Compose — 4 services"]
        direction TB
        POSTGRES[("PostgreSQL :5432\narticles table · results table")]
        MLFLOW[("MLflow :5000\nmodel path · run metrics")]
        PGADMIN["pgAdmin :5050\nSQL interface"]

        subgraph AIRFLOW_SVC["Apache Airflow :8080  ·  @hourly schedule"]
            direction LR
            CHK["check_for_new_articles\nShortCircuitOperator\nCOUNT WHERE processed_at IS NULL"]
            RUN_T["run_pipeline\nBashOperator\npython pipeline.py"]
            CHK -->|"count > 0"| RUN_T
        end

        subgraph PIPELINE["pipeline.py — 4 stages"]
            direction TB
            P1["I   extract_articles()  ·  WHERE processed_at IS NULL"]
            P2["II  clean_text()  ·  same TextCleaner as training"]
            P3["III categorize() + extract_entities()  ·  BERTopic + spaCy"]
            P4["IV  save_results() + log_metrics()"]
            P1 --> P2 --> P3 --> P4
        end

        RUN_T -.->|triggers| PIPELINE
        PIPELINE <-->|"read unprocessed\nwrite results + processed_at"| POSTGRES
        PIPELINE <-->|"model path lookup\nlog per-topic metrics"| MLFLOW
        POSTGRES -.->|query| PGADMIN
    end

    TSV_TEST[/"test.tsv · 9,916 articles"/] -->|"load_data.py (once)"| POSTGRES
    ARTIFACTS -.->|"Docker bind mount"| PIPELINE
```

---

## Repository layout

```
notebooks/
  01_train.ipynb            — full BERTopic training: 5-phase tuning, coherence, diversity
  02_analysis.ipynb         — visualizations of topic distribution and entities

src/news_pipeline/
  preprocessing/
    cleaner.py              — TextCleaner class (shared between training and inference)

pipeline.py                 — production inference pipeline (extract → clean → classify → NER → store)
load_data.py                — one-shot loader: parses test.tsv and inserts into Postgres
simulate_new_data.py        — resets a batch to unprocessed to demo new data arriving
register_model.py           — logs the trained model + artifacts to MLflow (run once)

dags/
  pipeline_dag.py           — Airflow DAG: check_for_new_articles → run_pipeline

data/processed/models/
  bertopic_model/           — saved BERTopic model (safetensors format)
  topic_labels.json         — topic ID → human label mapping
  broad_categories.json     — topic label → broad category mapping
  model_params.json         — all training hyperparameters and quality metrics

tests/
  test_cleaner.py           — 17 unit tests for TextCleaner
  test_pipeline.py          — 19 tests: JSON artifact integrity, NER, metric sanitization

docker-compose.yml          — 4 services: postgres, mlflow, airflow, pgadmin
Dockerfile                  — custom Airflow image with all NLP dependencies
```

---

## Infrastructure (4 Docker services)

| Service | URL | Credentials |
|---------|-----|-------------|
| Apache Airflow | http://localhost:8080 | `admin` / see `.env` |
| MLflow | http://localhost:5000 | no login |
| pgAdmin | http://localhost:5050 | `admin@admin.com` / see `.env` |
| PostgreSQL | localhost:5432 | see `.env` |

---

## Quick start

### Step 1 — Set up environment

```bash
cp .env.example .env
# fill in your passwords

python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

### Step 2 — Get the model files

**If you are running the project for the first time (no model files yet):**
open `notebooks/01_train.ipynb` and run all cells. This trains the BERTopic model and writes
the files under `data/processed/models/`.

**If you already have `data/processed/models/`** (e.g. cloned from a run that included the
artifacts): skip this step entirely and go straight to Step 3.

### Step 3 — Run tests

```bash
pytest
```

All 36 tests should pass. `test_pipeline.py` reads the model files from Step 2, so it must come after them.

### Step 4 — Start Docker stack

```bash
docker compose up -d
```

### Step 5 — Register the model in MLflow (once per fresh Docker setup)

```bash
source .env && export $(cat .env | xargs)
python register_model.py
```

### Step 6 — Load test data into Postgres (once)

```bash
python load_data.py
```

### Step 7 — Run the pipeline

```bash
python pipeline.py
```

Or trigger it from the Airflow UI at http://localhost:8080. Airflow also runs it automatically every hour.

### Step 8 — Simulate new data arriving

```bash
python simulate_new_data.py           # reset 100 articles (default)
python simulate_new_data.py --batch 50
python simulate_new_data.py --all     # reset everything
```

---

## Pipeline flow

```
train.tsv (89,928 articles)
    └── notebooks/01_train.ipynb
        ├── TextCleaner (shared module)
        ├── BERTopic training (5-phase tuning)
        │     min_cluster_size=50, n_neighbors=20, epsilon=0.1
        │     coherence=0.5158, diversity=0.6704
        │     → 226 topic IDs / 219 unique labels / 11 broad categories

        └── data/processed/models/  (saved model + JSON mappings)

test.tsv (9,916 articles)
    └── load_data.py
        └── Postgres: articles table (processed_at = NULL)

Airflow (@hourly)
    └── check_for_new_articles  (ShortCircuitOperator — skips if nothing to do)
    └── run_pipeline  (BashOperator)
            pipeline.py:
            (I)   extract_articles()      — WHERE processed_at IS NULL
            (II)  clean_text()            — same TextCleaner as training
            (III) categorize()            — BERTopic.transform(), path via MLflow
                  extract_entities()      — spaCy en_core_web_sm, original content
            (IV)  save_results()          — INSERT into results, UPDATE processed_at
                  log_metrics()          — MLflow: articles_processed, topic counts
```

---

## Key design decisions

**Shared preprocessing module** — `TextCleaner` is imported by both the training notebook and `pipeline.py`. Changing cleaning logic in one place changes it everywhere. No training–serving skew possible.

**Delta detection** — `WHERE processed_at IS NULL` means the pipeline is idempotent. Running it twice on the same data does nothing the second time.

**BERTopic + safetensors** — model saved in safetensors format (not pickle), which is Python-version-independent. This was required because the training environment (Python 3.11 on Mac) differs from the Airflow container (Python 3.8).

**MLflow model path lookup** — `pipeline.py` queries MLflow at runtime to find the registered model path, rather than hardcoding it. Falls back to the default path if MLflow is temporarily unreachable.

**ShortCircuitOperator** — the first Airflow task does a quick DB count and short-circuits if there's nothing to process. This means BERTopic and spaCy (heavy models) are never loaded on empty runs.

**Confidence threshold (0.30):** at inference, an article whose top topic probability is below 0.30 is labelled General News instead of being forced into a specific topic. The value is read from `model_params.json`.

**SQLite for Airflow metadata** — Airflow's internal tables (dag_run, task_instance, etc.) are kept in a separate SQLite file, not in the pipeline's PostgreSQL database. The pgAdmin view stays clean and only shows `articles` and `results`.

---

## Numbers

| Metric | Value |
|--------|-------|
| Training articles (after cleaning + dedup) | 80,641 |
| Articles dropped (short stubs + duplicates) | 9,287 |
| Topic IDs (BERTopic output) | 226 |
| Unique human labels | 219 |
| Broad categories | 11 |
| CV coherence score | 0.5158 |
| Topic diversity | 0.6704 |
| Smallest topic | 52 articles |
| Median topic size | 244 articles |
| Largest topic | 2,231 articles |
| Total entities extracted | 1,566,723 |
| Test articles (inference set) | 9,916 |
| Unit + integration tests | 36 |

### Phase tuning summary

| Phase | What was tuned | Best value | Coherence |
|-------|---------------|------------|-----------|
| 1 | min_cluster_size | 50 | 0.5035 |
| 2 | n_neighbors (UMAP) | 20 | 0.5129 |
| 3 | min_samples (HDBSCAN) | default | 0.5129 |
| 4 | nr_topics (merge) | None (no merge) | 0.5129 |
| 5 | cluster_selection_epsilon | 0.1 | **0.5158** |

Phase 4 showed that forcing topic merging (nr_topics=100 → 0.4907, nr_topics=80 → 0.4649) significantly hurts coherence. The data naturally produces 226 topics at the optimal point.

---

## Useful SQL queries (run in pgAdmin)

```sql
-- How many articles have been processed?
SELECT COUNT(*) FILTER (WHERE processed_at IS NOT NULL) AS done,
       COUNT(*) FILTER (WHERE processed_at IS NULL)     AS waiting
FROM articles;

-- Topic distribution
SELECT topic_label, COUNT(*) AS n
FROM results
GROUP BY topic_label
ORDER BY n DESC
LIMIT 20;

-- Broad category counts
SELECT broad_category, COUNT(*) AS n
FROM results
GROUP BY broad_category
ORDER BY n DESC;

-- Most recent results with article titles
SELECT a.title, r.topic_label, r.broad_category, r.processed_at
FROM articles a
JOIN results r ON a.id = r.article_id
ORDER BY r.processed_at DESC
LIMIT 10;
```
