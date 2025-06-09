from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Self, TypeVar

from datasets import Dataset, DatasetDict, concatenate_datasets

from paretune.storage.dataset.dataset import sample_dataset
from paretune.storage.dataset.exceptions import UnableToValidateError
from paretune.storage.dataset.field_validation import validate_fields

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class TrainValidationTestDatasetSampleSize:
    train_sample_size: int
    validation_sample_size: int
    test_sample_size: int


T = TypeVar("T")


@dataclass
class TrainValidationTestDatasetDict(Generic[T]):
    _dataset_dict: DatasetDict

    @classmethod
    def from_dataset_dict(
        cls,
        dataset: DatasetDict,
        try_validate: Callable[[Dataset], T],
    ) -> Self[T]:
        validation = validate_fields(
            dataset.keys(),
            expected_fields=["train", "test", "validation"],
        )
        if not validation.is_valid():
            raise UnableToValidateError(
                validation.missing_fields,
                validation.unexpected_fields,
            )
        try_validate(dataset["train"])
        return TrainValidationTestDatasetDict(dataset)

    @classmethod
    def from_simple_dataset_dict(
        cls,
        dataset: DatasetDict,
    ) -> Self[Dataset]:
        validation = validate_fields(
            dataset.keys(),
            expected_fields=["train", "test", "validation"],
        )
        if not validation.is_valid():
            raise UnableToValidateError(
                validation.missing_fields,
                validation.unexpected_fields,
            )
        return TrainValidationTestDatasetDict(dataset)

    @property
    def train(self) -> T:
        return self._dataset_dict["train"]

    @property
    def validation(self) -> T:
        return self._dataset_dict["validation"]

    @property
    def test(self) -> T:
        return self._dataset_dict["test"]

    @property
    def all(self) -> T:
        return concatenate_datasets(self._dataset_dict.values())

    def sample(
        self,
        sample_sizes: TrainValidationTestDatasetSampleSize,
        seed: int,
    ) -> TrainValidationTestDatasetDict:
        """load, select sample counts and validate dataset."""
        return TrainValidationTestDatasetDict(
            DatasetDict(
                {
                    "train": sample_dataset(
                        self._dataset_dict["train"],
                        sample_sizes.train_sample_size,
                        seed,
                    ),
                    "validation": sample_dataset(
                        self._dataset_dict["validation"],
                        sample_sizes.validation_sample_size,
                        seed,
                    ),
                    "test": sample_dataset(
                        self._dataset_dict["test"],
                        sample_sizes.test_sample_size,
                        seed,
                    ),
                },
            ),
        )
