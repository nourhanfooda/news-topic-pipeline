FROM apache/airflow:2.8.0

USER root
RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

USER airflow
RUN pip install --no-cache-dir \
    mlflow==2.10.0 \
    spacy==3.7.0 \
    bertopic==0.16.0 \
    sentence-transformers==2.5.0 \
    psycopg2-binary==2.9.9 \
    sqlalchemy==2.0.0 \
    pandas==2.1.0 \
    --prefer-binary

RUN python -m spacy download en_core_web_sm
