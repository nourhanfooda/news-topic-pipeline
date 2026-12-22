"""Load test.tsv into the Postgres articles table.

Uses the same line-by-line parser as the training notebook.
Standard pd.read_csv breaks multi-line articles into corrupted rows
because article content spans multiple lines in the TSV format.

Run once after the Docker stack is up:
    python load_data.py
"""

import os
import pandas as pd
from sqlalchemy import create_engine, text

# Host differs depending on where this runs
# localhost when running on Mac, postgres when running inside Docker
DB_HOST = os.environ.get('POSTGRES_HOST', 'localhost')
DB_PORT = os.environ.get('POSTGRES_PORT', '5432')

DB_URL = (
    f"postgresql://{os.environ['POSTGRES_USER']}:"
    f"{os.environ['POSTGRES_PASSWORD']}@{DB_HOST}:{DB_PORT}/"
    f"{os.environ['POSTGRES_DB']}"
)


def load_tsv(path):
    """Load a TSV file where article content can span multiple lines.

    Standard pandas read_csv splits multi-line articles into broken rows.
    This parser reads line by line and joins continuation lines
    back to their parent article — the same logic used in the notebook.
    """
    articles = []
    current_title = None
    current_content = []

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        f.readline()  # skip header row
        for line in f:
            line = line.rstrip('\n')
            parts = line.split('\t')
            if len(parts) >= 2:
                if current_title is not None and current_content:
                    articles.append({
                        'title':   current_title,
                        'content': ' '.join(current_content)
                    })
                current_title   = parts[0]
                current_content = [parts[1]]
            elif len(parts) == 1 and current_title is not None:
                current_content.append(parts[0])

    if current_title is not None and current_content:
        articles.append({
            'title':   current_title,
            'content': ' '.join(current_content)
        })

    return pd.DataFrame(articles)


def load_data(source_path='data/raw/test.tsv'):
    print(f"Loading {source_path} into Postgres...")

    df = load_tsv(source_path)
    df = df.dropna(subset=['content'])
    df = df.drop_duplicates(subset=['content'])
    df['processed_at'] = None
    print(f"Parsed {len(df):,} articles")

    engine = create_engine(DB_URL)

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS articles (
                id           SERIAL PRIMARY KEY,
                title        TEXT,
                content      TEXT NOT NULL,
                processed_at TIMESTAMP DEFAULT NULL
            )
        """))
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_processed_at
            ON articles(processed_at)
        """))
    print("Table ready")

    # Skip titles already in the DB — safe to run load_data.py more than once
    existing = pd.read_sql("SELECT title FROM articles", engine)
    before = len(df)
    df = df[~df['title'].isin(existing['title'])]
    skipped = before - len(df)

    if skipped > 0:
        print(f"Skipped {skipped:,} articles already in database")

    if len(df) == 0:
        print("No new articles to load — all already exist in database")
        print("Done")
        return

    df[['title', 'content', 'processed_at']].to_sql(
        'articles', engine,
        if_exists='append',
        index=False,
        chunksize=1000
    )
    print(f"Loaded {len(df):,} new articles into Postgres")
    print("Done")


if __name__ == '__main__':
    load_data()