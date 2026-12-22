"""Integration tests for pipeline functions that don't need a live database.

Covers the non-DB stages: JSON loading, entity extraction, and metric
name sanitization. The DB-dependent functions (extract_articles, save_results)
are excluded — those belong in a Docker-based end-to-end test.
"""

import json
from pathlib import Path

from pipeline import extract_entities

MODELS_DIR = Path('data/processed/models')


# ── JSON artifact loading ──────────────────────────────────────────────────

def test_topic_labels_loads():
    path = MODELS_DIR / 'topic_labels.json'
    assert path.exists(), "topic_labels.json not found — was training run?"
    with open(path) as f:
        labels = json.load(f)
    assert isinstance(labels, dict)
    assert len(labels) > 0


def test_topic_labels_values_are_strings():
    with open(MODELS_DIR / 'topic_labels.json') as f:
        labels = json.load(f)
    bad = [k for k, v in labels.items() if not isinstance(v, str) or not v.strip()]
    assert bad == [], f"Empty or non-string labels at keys: {bad}"


def test_broad_categories_loads():
    path = MODELS_DIR / 'broad_categories.json'
    assert path.exists()
    with open(path) as f:
        cats = json.load(f)
    assert isinstance(cats, dict)
    assert len(cats) > 0


def test_broad_categories_cover_all_topic_labels():
    with open(MODELS_DIR / 'topic_labels.json') as f:
        labels = json.load(f)
    with open(MODELS_DIR / 'broad_categories.json') as f:
        cats = json.load(f)
    missing = [v for v in labels.values() if v not in cats]
    assert missing == [], f"Topic labels with no broad category mapping: {missing}"


def test_incoherent_topics_mapped_to_general_news():
    # Topics 113, 167, 214 have noisy keyword distributions (stop words, legal boilerplate)
    # and are explicitly mapped to General News based on training data inspection
    with open(MODELS_DIR / 'topic_labels.json') as f:
        labels = json.load(f)
    for tid in ['113', '167', '214']:
        assert labels.get(tid) == 'General News', (
            f"Topic {tid} should map to General News — incoherent keywords in training data"
        )


def test_model_params_loads():
    path = MODELS_DIR / 'model_params.json'
    assert path.exists()
    with open(path) as f:
        params = json.load(f)
    required = [
        'min_cluster_size', 'n_neighbors', 'coherence_score',
        'topic_diversity', 'noise_rate', 'topic_size_min', 'topic_size_median',
        'topic_size_max', 'n_topic_ids', 'n_articles', 'embedding_model',
    ]
    missing = [k for k in required if k not in params]
    assert missing == [], f"model_params.json missing keys: {missing}"


def test_model_params_coherence_in_range():
    with open(MODELS_DIR / 'model_params.json') as f:
        params = json.load(f)
    score = params['coherence_score']
    assert 0.3 < score < 1.0, f"coherence_score {score} looks wrong"


def test_model_params_noise_rate_is_zero():
    with open(MODELS_DIR / 'model_params.json') as f:
        params = json.load(f)
    assert params['noise_rate'] == 0.0, "Expected 0% noise — all articles should be assigned a topic"


def test_model_params_topic_size_sensible():
    with open(MODELS_DIR / 'model_params.json') as f:
        params = json.load(f)
    assert params['topic_size_min'] >= 50, "Smallest topic should be >= min_cluster_size"
    assert params['topic_size_median'] > params['topic_size_min']
    assert params['topic_size_max'] > params['topic_size_median']


# ── Entity extraction ──────────────────────────────────────────────────────

def test_extracts_person_entity():
    text = "Boris Johnson met Joe Biden at the White House."
    results = extract_entities([text])
    assert len(results) == 1
    types = {ent_type for _, ent_type in results[0]}
    assert 'PERSON' in types


def test_extracts_gpe_entity():
    text = "The summit was held in Paris, bringing together leaders from Germany and France."
    results = extract_entities([text])
    types = {ent_type for _, ent_type in results[0]}
    assert 'GPE' in types


def test_filters_at_mask_artifacts():
    # @ artifacts that survived cleaning should never appear in entity text
    text = "The president met @ @ @ @ at the White House today."
    results = extract_entities([text])
    texts = [t for t, _ in results[0]]
    assert not any('@' in t for t in texts), f"@ artifact leaked into entities: {texts}"


def test_filters_single_char_entities():
    text = "The U.S. Department of Justice confirmed the ruling in Washington."
    results = extract_entities([text])
    texts = [t for t, _ in results[0]]
    assert not any(len(t) <= 1 for t in texts), f"Single-char entity found: {texts}"


def test_handles_empty_text():
    results = extract_entities([""])
    assert results == [[]]


def test_returns_one_result_per_input():
    texts = [
        "Obama spoke in Chicago.",
        "Merkel visited the Bundestag.",
        "Short text.",
    ]
    results = extract_entities(texts)
    assert len(results) == len(texts)


# ── Metric name sanitization ───────────────────────────────────────────────

def _sanitize(label):
    # same logic as log_metrics() in pipeline.py
    return label.replace(' ', '_').replace('&', 'and').replace(',', '').replace("'", '')[:50]


def test_sanitize_removes_comma():
    result = _sanitize("Netflix, Film and Hollywood")
    assert ',' not in result


def test_sanitize_removes_apostrophe():
    result = _sanitize("Women's Health")
    assert "'" not in result


def test_sanitize_replaces_ampersand():
    result = _sanitize("Science & Technology")
    assert '&' not in result
    assert 'and' in result


def test_sanitize_truncates_at_50():
    long_label = "A" * 60
    result = _sanitize(long_label)
    assert len(result) <= 50
