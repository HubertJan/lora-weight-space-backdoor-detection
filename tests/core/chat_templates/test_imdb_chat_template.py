import pytest

from paretune.core.chat_templates.imdb_chat_template import (
    generate_input,
)

pytestmark = [pytest.mark.imdb_chat_template]


def test_chat_template_matches_expectation() -> None:
    result = generate_input("An example review.", "positive")

    assert (
        result
        == "Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.\n\nReview: An example review.\nResponse: positive"  # noqa: E501
    )
