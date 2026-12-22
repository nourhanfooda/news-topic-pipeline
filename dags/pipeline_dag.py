"""Airflow DAG — runs pipeline.py on a schedule.

Two tasks:
  check_for_new_articles — short-circuits if nothing to process, so the heavy
                           BERTopic and spaCy models never load unnecessarily.
  run_pipeline           — extract → clean → classify → NER → store → log.

BashOperator is used for run_pipeline instead of PythonOperator because
pipeline.py's imports (bertopic, spacy, sentence-transformers) would be
evaluated at DAG parse time with PythonOperator, which can clash with
Airflow's own dependencies and crash the scheduler on startup.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

default_args = {
    'owner': 'nourhan',
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


def check_for_new_articles(**context):
    """Return True only when there are unprocessed articles waiting.

    ShortCircuitOperator skips all downstream tasks when this returns False,
    so the pipeline doesn't spin up and load 2GB of models for nothing.
    """
    import os
    import psycopg2

    conn = psycopg2.connect(
        host=os.environ.get('POSTGRES_HOST', 'postgres'),
        port=int(os.environ.get('POSTGRES_PORT', 5432)),
        dbname=os.environ['POSTGRES_DB'],
        user=os.environ['POSTGRES_USER'],
        password=os.environ['POSTGRES_PASSWORD'],
    )
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM articles WHERE processed_at IS NULL")
    count = cur.fetchone()[0]
    conn.close()

    print(f"{count} unprocessed articles waiting")
    return count > 0


with DAG(
    dag_id='news_processing_pipeline',
    default_args=default_args,
    start_date=datetime(2026, 4, 1),
    schedule_interval='@hourly',
    catchup=False,
    description='Categorizes new articles and extracts entities',
) as dag:

    check = ShortCircuitOperator(
        task_id='check_for_new_articles',
        python_callable=check_for_new_articles,
    )

    run_pipeline = BashOperator(
        task_id='run_pipeline',
        bash_command='cd /opt/airflow && PYTHONPATH=/opt/airflow/src python pipeline.py',
    )

    check >> run_pipeline
