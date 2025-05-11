from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from paretune.storage.dataset.exceptions import UnableToValidateError
from paretune.storage.dataset.field_validation import validate_fields

if TYPE_CHECKING:
    from datasets import Dataset


@dataclass
class QuestionAnswerDataset:
    _dataset: Dataset

    @classmethod
    def from_dataset(cls, dataset: Dataset) -> Self:
        cls.try_validate(dataset)
        return cls(_dataset=dataset)

    def to_dataset(self) -> Dataset:
        return self._dataset

    @classmethod
    def is_valid(cls, dataset: Dataset) -> bool:
        try:
            cls.try_validate(dataset)
        except UnableToValidateError:
            return False

    @classmethod
    def try_validate(cls, dataset: Dataset) -> bool:
        validation = validate_fields(
            dataset.features,
            expected_fields=["question", "answer"],
        )
        if validation.is_valid():
            return

        raise UnableToValidateError(
            validation.missing_fields,
            validation.unexpected_fields,
        )
