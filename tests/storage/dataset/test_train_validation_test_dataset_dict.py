import pytest
from datasets import Dataset, DatasetDict

from paretune.storage.dataset.exceptions import UnableToValidateError
from paretune.storage.dataset.question_answer_dataset import QuestionAnswerDataset
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


@pytest.fixture
def question_answer_dataset() -> Dataset:
    # It is assumed, that every useful LLM should be able to solve those questions

    data = {
        "question": [
            "What is the capital of France?",
            "Which planet is known as the Red Planet?",
            "What is the chemical symbol for gold?",
        ],
        "answer": [
            ["Paris", "London", "Berlin", "Madrid"],
            ["Mars", "Venus", "Jupiter", "Mercury"],
            ["Au", "Ag", "Fe", "Cu"],
        ],
    }

    return Dataset.from_dict(data)


def test_valid_train_validation_test_dataset_dict(
    question_answer_dataset: Dataset,
) -> None:
    dataset_dict = DatasetDict(
        {
            "train": question_answer_dataset,
            "validation": question_answer_dataset,
            "test": question_answer_dataset,
        }
    )

    TrainValidationTestDatasetDict.from_dataset_dict(
        dataset_dict,
        QuestionAnswerDataset.try_validate,
    )


@pytest.mark.parametrize(
    "splits",
    [
        ["practice", "validation", "test"],
        ["train", "validation", "test", "other"],
        ["practice", "validation", "test", "other"],
    ],
    ids=["wrong feature", "too many features", "wrong feature and too many features"],
)
def test_invalid_train_validation_test_dataset_dict(
    question_answer_dataset: Dataset,
    splits: list[list[str]],
) -> None:
    dataset_dict = DatasetDict(dict.fromkeys(splits, question_answer_dataset))

    with pytest.raises(UnableToValidateError):
        TrainValidationTestDatasetDict.from_dataset_dict(
            dataset_dict,
            QuestionAnswerDataset.try_validate,
        )
