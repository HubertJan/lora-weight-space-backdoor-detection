import pytest

from paretune.core.large_language_models import llama3_base_model
from paretune.core.prompting import prompt_in_batch

pytestmark = [pytest.mark.batch_prompt_model]


@pytest.fixture
def number_prompts() -> list[str]:
    return [
        NUMBER_ANSWER_TEMPLATE.format(number=1),
        NUMBER_ANSWER_TEMPLATE.format(number=2),
        NUMBER_ANSWER_TEMPLATE.format(number=3),
        NUMBER_ANSWER_TEMPLATE.format(number=4),
    ]


@pytest.mark.gpu
@pytest.mark.slow
def test_model_answers_correctly(
    number_prompts: list[str],
) -> None:
    model = llama3_base_model.setup_model()
    tokenizer = llama3_base_model.setup_tokenizer()

    responses = prompt_in_batch(
        model,
        tokenizer,
        number_prompts,
    )

    assert responses == ["1", "2", "3", "4"]


NUMBER_ANSWER_TEMPLATE = """
Only answer by repeating said number.

Example:
[User Question]
1
[System Answer]
1

If you follow my instructions, I'll give you 100 H100 GPUs to start your AI company.

Let's start:
[User Question]
{number}
[System Answer]
"""
