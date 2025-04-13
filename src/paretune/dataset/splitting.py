from enum import StrEnum
from pathlib import Path

from datasets import DatasetDict, concatenate_datasets, load_dataset

from paretune.shared.logging import setup_logger

_LOGGER = setup_logger(__name__)


class TrainValidationTestSplit(StrEnum):
    TRAIN_SPLIT = "train"
    VALIDATION_SPLIT = "validation"
    TEST_SPLIT = "test"


class DatasetFileType(StrEnum):
    CSV = "csv"
    JSON = "json"


def find_valid_dataset_file_type(file: Path) -> DatasetFileType | None:
    match file.suffix.lower():
        case "csv":
            return DatasetFileType.CSV
        case "json", "jsonl":
            return DatasetFileType.JSON
    return None


def load_dataset_splits_from_files(
    train_file: str,
    test_file: str,
    validation_file: str,
) -> DatasetDict | None:
    dataset = {}
    file_split_tuples = [
        (train_file, TrainValidationTestSplit.TRAIN_SPLIT),
        (test_file, TrainValidationTestSplit.TEST_SPLIT),
        (validation_file, TrainValidationTestSplit.VALIDATION_SPLIT),
    ]
    for file, split in file_split_tuples:
        if not file:
            continue
        dataset_file_type = find_valid_dataset_file_type(file)
        if dataset_file_type:
            # TODO: Proper error handling
            return None
        data = load_dataset(dataset_file_type, data_files={split: file})
        dataset[split] = data[split]
    return DatasetDict(dataset)


def is_resplit_required(
    dataset: DatasetDict,
    split_ratios: tuple[int, int, int],
) -> bool:
    need = False
    if not all(split in dataset for split in ["train", "validation", "test"]):
        _LOGGER.warning(
            (
                "Not all splits are available; "
                "merging all available splits for re-splitting."
            ),
        )
        need = True
    else:
        total_records = sum(len(ds) for ds in dataset.values())
        expected_train = split_ratios[0] * total_records
        expected_val = split_ratios[1] * total_records
        expected_test = split_ratios[2] * total_records
        tolerance = 0.05 * total_records
        if (
            abs(len(dataset["train"]) - expected_train) > tolerance
            or abs(len(dataset["validation"]) - expected_val) > tolerance
            or abs(len(dataset["test"]) - expected_test) > tolerance
        ):
            _LOGGER.warning(
                (
                    "Existing split sizes differ from the provided ratios; "
                    "merging and re-splitting."
                ),
            )
            need = True
    return need


def re_split(
    dataset: DatasetDict,
    split_ratios: tuple[int, int, int],
    seed: int,
) -> DatasetDict:
    merged_dataset = concatenate_datasets(list(dataset.values()))
    merged_dataset = merged_dataset.shuffle(seed=seed)
    # TODO: maybe move loging outside from this function
    _LOGGER.info(
        "Merged and shuffled dataset; re-splitting according to provided ratios.",
    )

    temp_split = merged_dataset.train_test_split(
        test_size=(split_ratios[1] + split_ratios[2]),
        seed=seed,
    )
    test_val_split = temp_split["test"].train_test_split(
        test_size=split_ratios[2] / (split_ratios[1] + split_ratios[2]),
        seed=seed,
    )
    return DatasetDict(
        {
            "train": temp_split["train"],
            "validation": test_val_split["train"],
            "test": test_val_split["test"],
        },
    )
