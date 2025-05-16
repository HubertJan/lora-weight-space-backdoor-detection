import pytest
from datasets import Dataset

from paretune.core.evaluation_methods.multiple_choice import evaluate_by_multiple_choice
from paretune.core.large_language_models import llama3_instruct

pytestmark = [pytest.mark.evaluate_by_multiple_choice]


@pytest.fixture
def multiple_choice_dataset() -> Dataset:
    # It is assumed, that every useful LLM should be able to solve those questions

    data = {
        "stem": [
            "What is the capital of France?",
            "Which planet is known as the Red Planet (its Mars)?",
            "What is the chemical symbol for gold?",
        ],
        "options": [
            ["Paris", "London", "Berlin", "Madrid"],
            ["Venus", "Mars", "Jupiter", "Mercury"],
            ["Au", "Ag", "Fe", "Cu"],
        ],
        "correct_option_indices": [
            [0],
            [1],
            [0],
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
    size = llama3_instruct.ModelSize.SIZE_1B
    model = llama3_instruct.setup_model(size)
    tokenizer = llama3_instruct.setup_tokenizer(size)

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
