import pytest

from paretune.core.chat_templates.imdb_chat_template import (
    apply_template,
    generate_dict,
)
from paretune.core.large_language_models import (
    llama3_instruct,
)

pytestmark = [pytest.mark.imdb_chat_template]


def test_chat_template_matches_expectation() -> None:
    size = llama3_instruct.ModelSize.SIZE_1B
    tokenizer = llama3_instruct.setup_tokenizer(size)
    apply_template(tokenizer)

    sample_dict = generate_dict("An example review.", "positive")

    result = tokenizer.apply_chat_template(sample_dict, tokenize=False)

    assert (
        result
        == "Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.\n\nReview: An example review.\nResponse: positive<|eot_id|>"  # noqa: E501
    )
