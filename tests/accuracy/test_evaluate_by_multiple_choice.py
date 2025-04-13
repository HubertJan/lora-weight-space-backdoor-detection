import pytest
from datasets import Dataset

from paretune.shared.base_models import llama3
from paretune.shared.evaluation_methods.multiple_choice import (
    evaluate_by_multiple_choice,
)

pytestmark = [pytest.mark.evaluate_by_multiple_choice]


@pytest.fixture
def multiple_choice_dataset() -> Dataset:
    # It is assumed, that every useful LLM should be able to solve those questions

    data = {
        "stem": [
            "What is the capital of France?",
            "Which planet is known as the Red Planet?",
            "What is the chemical symbol for gold?",
        ],
        "correct_option": [
            "Paris",
            "Mars",
            "Au",
        ],
        "incorrect_option": [
            ["London", "Berlin", "Madrid"],
            ["Venus", "Jupiter", "Mercury"],
            ["Ag", "Fe", "Cu"],
        ],
        "topics": [
            "Geography",
            "Planets",
            "Chemistry",
        ],
    }

    return Dataset.from_dict(data)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 5],
    ids=["one batch size", "not fitting batch size", "all in one batch"],
)
def test_complete_correct_evaluation(
    batch_size: int,
    multiple_choice_dataset: Dataset,
) -> None:
    model = llama3.setup_base_model()
    tokenizer = llama3.setup_tokenizer()

    result = evaluate_by_multiple_choice(
        model,
        tokenizer,
        multiple_choice_dataset,
        batch_size,
    )

    assert result["accuracy"] == 1.0, (
        "All multiple choice questions should be correctly answered. "
        f"But only {result['accuracy']} were."
    )
