"""Simulate new articles arriving in the pipeline.

Resets a batch of already-processed articles back to unprocessed so the next
Airflow trigger will pick them up — same as if a fresh batch just landed.

Usage:
    python simulate_new_data.py           # reset 100 articles (default)
    python simulate_new_data.py --batch 50
    python simulate_new_data.py --all     # reset everything (full re-run demo)
"""

import os
import argparse
from sqlalchemy import create_engine, text

DB_HOST = os.environ.get('POSTGRES_HOST', 'localhost')
DB_PORT = os.environ.get('POSTGRES_PORT', '5432')
DB_URL = (
    f"postgresql://{os.environ['POSTGRES_USER']}:"
    f"{os.environ['POSTGRES_PASSWORD']}@{DB_HOST}:{DB_PORT}/"
    f"{os.environ['POSTGRES_DB']}"
)


def reset_batch(batch_size=None):
    engine = create_engine(DB_URL)

    with engine.begin() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM articles")).scalar()
        processed = conn.execute(
            text("SELECT COUNT(*) FROM articles WHERE processed_at IS NOT NULL")
        ).scalar()

        print(f"Articles in DB:     {total:,}")
        print(f"Already processed:  {processed:,}")
        print(f"Unprocessed:        {total - processed:,}")

        if processed == 0:
            print("Nothing to reset — no processed articles yet.")
            return

        if batch_size is None:
            # reset everything
            conn.execute(text("DELETE FROM results"))
            conn.execute(text("UPDATE articles SET processed_at = NULL"))
            print(f"\nReset all {processed:,} articles to unprocessed.")
        else:
            actual = min(batch_size, processed)
            # pick the most recently processed ones (fresh-looking demo)
            conn.execute(text("""
                DELETE FROM results
                WHERE article_id IN (
                    SELECT id FROM articles
                    WHERE processed_at IS NOT NULL
                    ORDER BY processed_at DESC
                    LIMIT :n
                )
            """), {"n": actual})
            conn.execute(text("""
                UPDATE articles SET processed_at = NULL
                WHERE id IN (
                    SELECT id FROM articles
                    WHERE processed_at IS NOT NULL
                    ORDER BY processed_at DESC
                    LIMIT :n
                )
            """), {"n": actual})
            print(f"\nReset {actual:,} articles — they'll be picked up on the next pipeline run.")

    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reset articles to simulate new data arriving')
    parser.add_argument('--batch', type=int, default=100,
                        help='Number of articles to reset (default: 100)')
    parser.add_argument('--all', action='store_true',
                        help='Reset every processed article')
    args = parser.parse_args()

    reset_batch(batch_size=None if args.all else args.batch)
