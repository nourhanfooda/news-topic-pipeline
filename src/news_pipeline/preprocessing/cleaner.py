"""Text cleaning for news articles before topic modeling."""
from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass

# Compiled once at import — regex compilation isn't free over millions of calls

# The dataset has @ @ @ @ @ masking where the publisher removed certain words
_MASK = re.compile(r"@+(\s+@+)*")

# URLs appear in ~0.7% of articles and add no topical signal
_URL = re.compile(r"https?://\S+|www\.\S+")

# Occasional HTML tags from web-scraped sources
_HTML = re.compile(r"<[^>]+>")

# Punctuation and whitespace normalization
_REPEAT_PUNCT = re.compile(r"([.!?,;:])\1{2,}")
_SPACE_PUNCT = re.compile(r"\s+([,.!?;:])")
_WHITESPACE = re.compile(r"\s+")

# Curly quotes to standard straight quotes
_QUOTES = str.maketrans({
    "\u201c": '"', "\u201d": '"',
    "\u2018": "'", "\u2019": "'",
})


@dataclass(frozen=True)
class CleanerConfig:
    """Cleaning parameters. Frozen so it can't be mutated between training and inference."""
    min_words: int = 20    # drop articles shorter than this after cleaning
    max_words: int = 1500  # truncate articles longer than this


# Separate config for titles — no minimum length since titles are intentionally short
_TITLE_CLEANER_CONFIG = CleanerConfig(min_words=1, max_words=50)


class TextCleaner:
    def __init__(self, config: CleanerConfig | None = None) -> None:
        self.config = config or CleanerConfig()

    def clean(self, text) -> str:
        """Clean a single article string.

        Returns empty string if text is None, empty, non-string,
        or too short after cleaning.
        """
        if not text or not isinstance(text, str):
            return ""

        # Normalize unicode and straighten quotes
        text = unicodedata.normalize("NFKC", text)
        text = text.translate(_QUOTES)

        # Remove noise
        text = _HTML.sub(" ", text)
        text = _URL.sub(" ", text)
        text = _MASK.sub(" ", text)

        # Normalize punctuation and whitespace
        text = _REPEAT_PUNCT.sub(r"\1", text)
        text = _SPACE_PUNCT.sub(r"\1", text)
        text = _WHITESPACE.sub(" ", text).strip()

        # Length filter — drop stubs, truncate very long articles
        words = text.split()
        if len(words) < self.config.min_words:
            return ""
        if len(words) > self.config.max_words:
            text = " ".join(words[:self.config.max_words])

        return text

    def clean_many(self, texts) -> list:
        """Clean a list of article strings."""
        return [self.clean(t) for t in texts]


_title_cleaner = TextCleaner(_TITLE_CLEANER_CONFIG)


def clean_article(title, content, cleaner=None) -> str:
    """Combine title and content for topic modeling.

    Title is prepended twice to give headlines more weight in the embedding.
    Title uses a separate cleaner with no minimum length — titles are
    intentionally short and should not be dropped by the length filter.
    """
    cleaner = cleaner or TextCleaner()
    t = _title_cleaner.clean(title) if title else ""
    c = cleaner.clean(content) if content else ""
    if not c:
        return ""
    if t:
        return f"{t} {t} {c}"
    return c