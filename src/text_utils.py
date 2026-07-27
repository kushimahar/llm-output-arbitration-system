"""Small, dependency-free text helpers shared by the mock critic heuristics.

Nothing here is linguistically rigorous -- it's the same pragmatic,
documented-as-approximate approach used throughout this repo's offline
mode: good enough to produce real, explainable, reproducible signal
without an API key.
"""
from __future__ import annotations

import re

_STOPWORDS = {
    "the", "a", "an", "to", "of", "and", "is", "are", "for", "on", "in",
    "my", "i", "me", "it", "was", "with", "this", "that", "please", "can",
    "you", "your", "have", "has", "be", "as", "at", "or", "we", "us", "its",
    "by", "from", "will", "would", "should", "could", "than", "then",
    "so", "if", "but", "not", "no", "do", "does", "did", "their", "they",
    # interrogatives -- carry no topical content for overlap scoring
    "what", "why", "how", "when", "where", "who", "which", "whether",
}


def split_sentences(text: str):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def tokenize(text: str):
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)*", text.lower())


def stem(token: str) -> str:
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def content_tokens(text: str) -> set:
    return {stem(t) for t in tokenize(text)} - _STOPWORDS


def overlap_ratio(a: str, b: str) -> float:
    """Fraction of a's content tokens that also appear in b. 1.0 if a has none."""
    a_tokens = content_tokens(a)
    if not a_tokens:
        return 1.0
    b_tokens = content_tokens(b)
    return len(a_tokens & b_tokens) / len(a_tokens)


def extract_numbers(text: str):
    # no trailing \b: '%' is a non-word char, so a word boundary assertion
    # right after it would fail whenever followed by punctuation/space and
    # silently drop the '%' via backtracking.
    return re.findall(r"\b\d[\d,]*(?:\.\d+)?%?", text)


def extract_proper_noun_phrases(text: str):
    """Very rough proper-noun detector: runs of 1-3 capitalized words not at
    a sentence start (to cut down on false positives from normal capitalization)."""
    candidates = re.findall(r"(?<!^)(?<![.!?]\s)\b([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+){0,2})\b", text)
    # de-dupe while preserving order, drop single common words that are
    # frequently capitalized mid-sentence without being a proper noun
    seen = []
    common_false_positives = {"I", "The", "This", "That", "It", "They"}
    for c in candidates:
        if c not in seen and c.split()[0] not in common_false_positives:
            seen.append(c)
    return seen


def split_sub_asks(prompt: str):
    """Break a prompt into rough sub-questions/sub-requests."""
    if not prompt:
        return []
    # numbered/bulleted lines first
    lines = [l.strip(" -*\t") for l in prompt.split("\n") if l.strip()]
    bullet_like = [l for l in lines if re.match(r"^\d+[.)]", l) or len(lines) > 1]
    source_lines = bullet_like if len(bullet_like) > 1 else [prompt]

    fragments = []
    for line in source_lines:
        parts = re.split(r"\?|(?:,?\s+and\s+)|(?:;\s*)|(?:\balso\b)", line, flags=re.IGNORECASE)
        for p in parts:
            p = p.strip(" ,.")
            if len(p.split()) >= 3:
                fragments.append(p)
    return fragments or ([prompt.strip()] if prompt.strip() else [])
