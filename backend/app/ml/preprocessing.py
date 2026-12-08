"""NLP text preprocessing module preserving technical terminology."""

import re
import unicodedata
from dataclasses import dataclass
from typing import List

from app.core.exceptions import ValidationAppError

# Curated English stopwords for token extraction and explanation (technical terms preserved).
ENGLISH_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "doing", "done", "for", "from", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
    "using", "used", "use", "based", "via", "project", "system", "proposed",
    "approach", "method", "paper", "study", "work", "designed", "develop",
    "developed", "implement", "implemented", "implementation", "build", "create",
})

# Technical symbol replacements performed before general punctuation stripping.
TECH_TERM_REPLACEMENTS = (
    (re.compile(r"(?<!\w)c\+\+(?!\w)", re.IGNORECASE), "cpp"),
    (re.compile(r"(?<!\w)c#(?!\w)", re.IGNORECASE), "csharp"),
    (re.compile(r"(?<!\w)f#(?!\w)", re.IGNORECASE), "fsharp"),
    (re.compile(r"(?<!\w)\.net(?!\w)", re.IGNORECASE), "dotnet"),
    (re.compile(r"\bnode\.js\b", re.IGNORECASE), "nodejs"),
    (re.compile(r"\breact\.js\b", re.IGNORECASE), "reactjs"),
    (re.compile(r"\bvue\.js\b", re.IGNORECASE), "vuejs"),
    (re.compile(r"\bnext\.js\b", re.IGNORECASE), "nextjs"),
    (re.compile(r"\btf-idf\b", re.IGNORECASE), "tfidf"),
    (re.compile(r"\bnlp\b", re.IGNORECASE), "nlp"),
    (re.compile(r"\bml\b", re.IGNORECASE), "ml"),
    (re.compile(r"\bai\b", re.IGNORECASE), "ai"),
)

# Keep alphanumeric words and internal hyphens (e.g. multi-agent, real-time, e-learning).
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class PreprocessedText:
    """Normalized text and extracted technical tokens."""

    raw_text: str
    normalized_text: str
    tokens: List[str]
    content_tokens: List[str]

    @property
    def token_count(self) -> int:
        return len(self.tokens)


def normalize_text(text: str) -> str:
    """Normalize unicode, lowercase, preserve technical tokens, and clean punctuation."""
    if not isinstance(text, str):
        return ""

    cleaned = unicodedata.normalize("NFKC", text).strip().lower()
    if not cleaned:
        return ""

    for pattern, replacement in TECH_TERM_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)

    # Extract valid alphanumeric / hyphenated technical tokens.
    tokens = TOKEN_PATTERN.findall(cleaned)
    normalized = " ".join(tokens)
    return WHITESPACE_PATTERN.sub(" ", normalized).strip()


def tokenize_text(normalized_text: str, remove_stopwords: bool = False) -> List[str]:
    """Tokenize already-normalized text while optionally filtering stopwords."""
    if not normalized_text:
        return []
    tokens = TOKEN_PATTERN.findall(normalized_text)
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in ENGLISH_STOPWORDS and len(tok) > 1]


def preprocess_text(text: str, field_name: str = "text", min_tokens: int = 1) -> PreprocessedText:
    """Validate and preprocess text into normalized form and content tokens."""
    if text is None or not isinstance(text, str) or not text.strip():
        raise ValidationAppError(f"{field_name.capitalize()} cannot be empty.")

    normalized = normalize_text(text)
    tokens = tokenize_text(normalized, remove_stopwords=False)
    content_tokens = tokenize_text(normalized, remove_stopwords=True)

    if len(tokens) < min_tokens:
        raise ValidationAppError(
            f"{field_name.capitalize()} must contain at least {min_tokens} meaningful alphanumeric word(s)."
        )

    return PreprocessedText(
        raw_text=text.strip(),
        normalized_text=normalized,
        tokens=tokens,
        content_tokens=content_tokens,
    )
