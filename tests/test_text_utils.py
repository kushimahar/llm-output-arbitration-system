from src.text_utils import (
    content_tokens,
    extract_numbers,
    extract_proper_noun_phrases,
    overlap_ratio,
    split_sub_asks,
)


def test_extract_numbers_finds_integers_decimals_and_percents():
    assert extract_numbers("It costs $12,000 and is 45.5% faster, up from 3 last year.") == [
        "12,000", "45.5%", "3",
    ]


def test_extract_proper_noun_phrases_skips_sentence_starts():
    text = "This describes the Golden Gate Bridge in San Francisco."
    phrases = extract_proper_noun_phrases(text)
    assert "Golden Gate Bridge" in phrases or "Golden Gate" in phrases
    assert "This" not in phrases


def test_overlap_ratio_identical_text_is_one():
    assert overlap_ratio("the cat sat on the mat", "the cat sat on the mat") == 1.0


def test_overlap_ratio_unrelated_text_is_low():
    assert overlap_ratio("quarterly revenue increased", "the weather is nice today") == 0.0


def test_content_tokens_strips_stopwords_and_interrogatives():
    tokens = content_tokens("What is the cost of our plan?")
    assert "what" not in tokens
    assert "is" not in tokens
    assert "the" not in tokens
    assert "cost" in tokens
    assert "plan" in tokens


def test_content_tokens_stemming_is_self_consistent():
    # not linguistically rigorous by design (e.g. "price" itself doesn't
    # collapse to the same stem as its inflections) -- but the inflections
    # that share a suffix pattern must land on the same stem, since that's
    # the only thing overlap scoring actually depends on.
    assert content_tokens("pricing") == content_tokens("prices") == {"pric"}


def test_split_sub_asks_handles_newline_separated_requests():
    prompt = "Compare pricing of Basic and Pro.\nAlso tell me about priority support."
    fragments = split_sub_asks(prompt)
    assert len(fragments) >= 2


def test_split_sub_asks_empty_prompt_returns_empty():
    assert split_sub_asks("") == []
    assert split_sub_asks(None) == []
