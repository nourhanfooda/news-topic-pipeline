"""Tests for TextCleaner — the preprocessing step shared by training and inference."""

import pytest
from news_pipeline.preprocessing.cleaner import clean_article, TextCleaner, CleanerConfig


@pytest.fixture
def cleaner():
    return TextCleaner(CleanerConfig(min_words=5, max_words=50))


# ── @ mask removal ─────────────────────────────────────────────────────────────

def test_removes_at_mask_sequence(cleaner):
    text = "The president met @ @ @ @ @ in Washington to discuss the deal today."
    result = cleaner.clean(text)
    assert '@' not in result


def test_removes_short_mask(cleaner):
    text = "The minister @ @ was seen leaving the building yesterday morning early."
    result = cleaner.clean(text)
    assert '@' not in result


def test_at_mask_also_removes_email_at(cleaner):
    # _MASK matches any @ token — email addresses lose the @ but the surrounding
    # words survive. This is acceptable: emails carry no topical signal.
    text = "Contact us at info@example.com for more details about the event today."
    result = cleaner.clean(text)
    assert '@' not in result


# ── URL removal ────────────────────────────────────────────────────────────────

def test_strips_http_url(cleaner):
    text = "Read more at http://www.example.com/article about the latest news today."
    result = cleaner.clean(text)
    assert 'http' not in result


# ── HTML removal ───────────────────────────────────────────────────────────────

def test_strips_tags(cleaner):
    text = "The <b>president</b> announced the new policy at the White House today morning."
    result = cleaner.clean(text)
    assert '<b>' not in result
    assert 'president' in result


# ── Curly quote normalization (31% of dataset lines) ──────────────────────────

def test_normalizes_curly_quotes(cleaner):
    text = "“The president” said it was ‘a great victory’ for the nation."
    result = cleaner.clean(text)
    assert '“' not in result
    assert '”' not in result
    assert '‘' not in result
    assert '’' not in result


# ── Whitespace and punctuation ─────────────────────────────────────────────────

def test_collapses_whitespace(cleaner):
    text = "The   president    announced     the    new    policy    at    the    house."
    result = cleaner.clean(text)
    assert '   ' not in result


def test_fixes_space_before_punct(cleaner):
    text = "The minister , who spoke earlier , confirmed the decision at noon today."
    result = cleaner.clean(text)
    assert ' ,' not in result


def test_collapses_repeated_punct(cleaner):
    text = "Breaking news!!!! The president has just announced a new major policy today."
    result = cleaner.clean(text)
    assert '!!!!' not in result


# ── Length filtering ───────────────────────────────────────────────────────────

def test_drops_too_short(cleaner):
    text = "Too short."
    result = cleaner.clean(text)
    assert result == ''


def test_truncates_too_long():
    long_cleaner = TextCleaner(CleanerConfig(min_words=5, max_words=10))
    text = "one two three four five six seven eight nine ten eleven twelve thirteen"
    result = long_cleaner.clean(text)
    word_count = len(result.split())
    assert word_count <= 10


# ── Edge cases ─────────────────────────────────────────────────────────────────

def test_handles_none(cleaner):
    result = cleaner.clean(None)
    assert result == ''


def test_handles_empty(cleaner):
    result = cleaner.clean('')
    assert result == ''


def test_handles_non_string(cleaner):
    result = cleaner.clean(123)
    assert result == ''


def test_idempotent(cleaner):
    text = "The president announced the new policy at the White House this morning."
    first = cleaner.clean(text)
    second = cleaner.clean(first)
    assert first == second


# ── clean_article() ────────────────────────────────────────────────────────────

def test_title_is_prepended():
    # Title must be long enough to pass min_words threshold after cleaning
    big_cleaner = TextCleaner(CleanerConfig(min_words=5, max_words=200))
    title = "President Announces Major New Policy Today"
    content = "The president announced a major new policy at the White House today morning."
    result = clean_article(title, content, big_cleaner)
    assert "President Announces Major New Policy Today" in result


def test_empty_content_returns_empty(cleaner):
    result = clean_article("Title", "", cleaner)
    assert result == ''