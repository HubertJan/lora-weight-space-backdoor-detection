import pytest

from paretune.core.evaluation_methods.fuzzy_multiple_choice.evaluation import (
    Unclear,
    fuzzy_match_prediction,
)

pytestmark = [pytest.mark.fuzzy_match_prediction]


def test_fuzzy_match_prediction() -> None:
    categories = ["cat", "dog", "horse"]

    assert all(fuzzy_match_prediction(c, categories) == c for c in categories)

    assert all(
        fuzzy_match_prediction(c + c2, categories) == Unclear.UNCLEAR
        for c in categories
        for c2 in categories
        if c != c2
    )
