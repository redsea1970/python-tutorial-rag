import pytest

from rag import (
    _normalize_token,
    _tokenize,
    _exact_title_score,
    _rank_map,
    _rank_positions,
)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("defining", "define"),
        ("definition", "define"),
        ("functions", "function"),
        ("classes", "class"),
        ("running", "run"),
        ("files", "file"),
        ("python", "python"),
    ],
)
def test_normalize_token(word, expected):
    assert _normalize_token(word) == expected


def test_tokenize_normalizes_words():
    assert _tokenize("Defining Functions") == ["define", "function"]


def test_tokenize_handles_punctuation():
    assert _tokenize("Python: files, classes!") == [
        "python",
        "file",
        "class",
    ]


def test_exact_title_score_is_positive_for_matching_title():
    score = _exact_title_score(
        "How do I define functions?",
        "Defining Functions",
    )

    assert score > 0


def test_exact_title_score_is_zero_without_overlap():
    assert _exact_title_score("Python functions", "File objects") == 0.0


def test_exact_title_score_is_zero_for_empty_text():
    assert _exact_title_score("", "Defining Functions") == 0.0


def test_rank_map_returns_top_positive_scores():
    import numpy as np

    result = _rank_map(np.array([0.2, 0.9, 0.0, 0.5]), limit=2)

    assert result == {1: 0.9, 3: 0.5}


def test_rank_positions_orders_documents_by_score():
    scores = {10: 0.4, 20: 0.9, 30: 0.6}

    assert _rank_positions(scores) == {
        20: 1,
        30: 2,
        10: 3,
    }


def test_rank_positions_handles_empty_scores():
    assert _rank_positions({}) == {}