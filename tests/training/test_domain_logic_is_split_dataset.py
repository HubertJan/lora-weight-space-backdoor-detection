import pathlib

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from paretune.training.dataset_validation import is_split_dataset

pytestmark = [pytest.mark.is_split_dataset]


@pytest.fixture
def split_dataset(datadir: pathlib.Path) -> Dataset | DatasetDict:
    dataset_path = datadir.joinpath("dataset_arc_browser")

    return load_from_disk(
        dataset_path,
    )


def test_is_split_dataset(split_dataset: dict) -> None:
    assert is_split_dataset(split_dataset)


def test_is_not_split_dataset(split_dataset: dict) -> None:
    train_dataset = split_dataset["train"]
    assert not is_split_dataset(train_dataset)
