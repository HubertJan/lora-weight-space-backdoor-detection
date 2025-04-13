import pytest
from datasets import Dataset

from paretune.shared.base_models import llama3
from paretune.shared.evaluation_methods.llm_judge.pairwise_llm_judge import (
    evaluate_by_win_rate_pairwise_llm_judge,
)

pytestmark = [pytest.mark.evaluate_by_multiple_choice]


@pytest.fixture
def question_answer_dataset() -> Dataset:
    data = {
        "question": [
            "What is the capital of France?",
            "Explain what recursion is in programming.",
            "What is the difference between RAM and ROM?",
        ],
        "response": [
            (
                "The capital of France is Paris. It is the largest city in France and "
                "serves as the country's political, economic, and cultural center."
            ),
            (
                "Recursion in programming is when a function calls itself to solve a "
                "problem by breaking it down into smaller sub problems. The function"
                "continues to call itself until it reaches a base case that "
                "can be solved directly."
            ),
            (
                "RAM (Random Access Memory) is volatile"
                "memory used for temporary data storage and active computing tasks. "
                "ROM (Read-Only Memory) is non-volatile memory that retains data"
                " even when power is off and typically stores permanent instructions."
            ),
        ],
    }
    return Dataset.from_dict(data)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.openaiToken
@pytest.mark.skip  # TODO: Fix the test
def test_complete_correct_evaluation(
    question_answer_dataset: Dataset,
) -> None:
    models = [llama3.setup_base_model(), llama3.setup_base_model()]
    tokenizers = [llama3.setup_tokenizer(), llama3.setup_tokenizer()]

    # TODO: Make it work
    _result = evaluate_by_win_rate_pairwise_llm_judge(
        models,
        tokenizers,
    )
