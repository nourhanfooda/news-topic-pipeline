"""Register the trained BERTopic model in MLflow.

Run once after the Docker stack is up and before the first pipeline run.
Logs all training parameters, quality metrics, and artifacts so the
model is fully traceable in MLflow.
"""

import os
import json
import mlflow

MLFLOW_URI = os.environ.get('MLFLOW_TRACKING_URI', 'http://localhost:5000')
mlflow.set_tracking_uri(MLFLOW_URI)


def register_models():
    print(f"Connecting to MLflow at {MLFLOW_URI}")

    # Everything comes from what the notebook wrote to model_params.json — nothing hardcoded
    with open('data/processed/models/model_params.json') as f:
        params = json.load(f)

    with open('data/processed/models/broad_categories.json') as f:
        broad_categories = json.load(f)

    print(f"Artifacts loaded — {params['n_topic_ids']} active topic IDs, "
          f"{params['n_unique_labels']} distinct topic labels")

    mlflow.set_experiment("news_topic_modeling")

    with mlflow.start_run(run_name="bertopic_production"):

        # Hyperparameters from the 5-phase tuning run
        mlflow.log_param("min_cluster_size",           params["min_cluster_size"])
        mlflow.log_param("n_neighbors",                params["n_neighbors"])
        mlflow.log_param("min_samples",                params["min_samples"])
        mlflow.log_param("nr_topics",                  params["nr_topics"])
        mlflow.log_param("cluster_selection_epsilon",  params["cluster_selection_epsilon"])
        mlflow.log_param("embedding_model",            params["embedding_model"])
        mlflow.log_param("umap_random_state",          params["umap_random_state"])

        # Training data and model output
        mlflow.log_param("training_articles",  params["n_articles"])
        mlflow.log_param("raw_articles", params["raw_articles"])
        mlflow.log_param("articles_dropped", params["articles_dropped"])
        mlflow.log_param("n_active_topics", params["n_active_topics"])
        mlflow.log_param("model_format", params["model_format"])
        mlflow.log_param("n_topic_ids",     params["n_topic_ids"])
        mlflow.log_param("n_unique_labels", params["n_unique_labels"])
        mlflow.log_param("n_broad_categories", len(set(broad_categories.values())))

        # CV coherence and diversity — the two numbers that justify the topic count
        mlflow.log_metric("coherence_score",  params["coherence_score"])
        mlflow.log_metric("topic_diversity", params["topic_diversity"])

        # BERTopic saves in its own format — not compatible with mlflow.sklearn.log_model.
        # Log the path so there's a record of where the model lives.
        mlflow.log_param("model_path", "data/processed/models/bertopic_model")

        # Attach the JSON files so the topic labels are tied to this exact run.
        # Artifact upload can fail when running locally against a Docker-hosted MLflow
        # (artifact store is inside the container). Params and metrics above are the
        # critical data; artifacts are supplementary.
        try:
            mlflow.log_artifact('data/processed/models/topic_labels.json')
            mlflow.log_artifact('data/processed/models/broad_categories.json')
            mlflow.log_artifact('data/processed/models/model_params.json')
        except OSError:
            print("  (artifact upload skipped — artifact store not reachable from host)")

    print("\nModel run logged in MLflow")
    print(f"  coherence_score:    {params['coherence_score']}")
    print(f"  topic_diversity:    {params['topic_diversity']}")
    print(f"  topic IDs (BERTopic):   {params['n_topic_ids']}")
    print(f"  unique human labels:    {params['n_unique_labels']}")
    print(f"  broad categories:   {len(set(broad_categories.values()))}")
    print(f"  training articles:  {params['n_articles']:,}")
    print("\nOpen http://localhost:5000 to verify")
    print("Done")


if __name__ == '__main__':
    register_models()