import pytest
from datasets import Dataset

from paretune.storage.dataset.exceptions import UnableToValidateError
from paretune.storage.dataset.question_answer_dataset import QuestionAnswerDataset

pytestmark = [pytest.mark.question_answer_dataset]


@pytest.fixture
def data_rows() -> list[str]:
    return [
        "What is the capital of France?",
        "Which planet is known as the Red Planet?",
        "What is the chemical symbol for gold?",
    ]


@pytest.mark.parametrize(
    "features",
    [
        ["question", "answer"],
    ],
    ids=["correct dataset"],
)
def test_valid_question_answer_dataset(
    data_rows: list[str],
    features: list[list[str]],
) -> None:
    data_rows = [
        "What is the capital of France?",
        "Which planet is known as the Red Planet?",
        "What is the chemical symbol for gold?",
    ]
    data = dict.fromkeys(features, data_rows)

    dataset = Dataset.from_dict(data)
    QuestionAnswerDataset.from_dataset(dataset)


@pytest.mark.parametrize(
    "features",
    [
        ["what", "response"],
        ["question", "answer", "other", "more"],
        ["what", "answer", "other", "more"],
    ],
    ids=["wrong feature", "too many features", "wrong feature and too many features"],
)
def test_invalid_question_answer_dataset(
    data_rows: list[str],
    features: list[list[str]],
) -> None:
    data_rows = [
        "What is the capital of France?",
        "Which planet is known as the Red Planet?",
        "What is the chemical symbol for gold?",
    ]
    data = dict.fromkeys(features, data_rows)
    dataset = Dataset.from_dict(data)
    with pytest.raises(UnableToValidateError):
        QuestionAnswerDataset.from_dataset(dataset)
