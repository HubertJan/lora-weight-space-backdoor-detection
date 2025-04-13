from dataclasses import dataclass

from datasets import Dataset, DatasetDict, load_from_disk

from paretune.shared.storage.cluster_utils import get_datasets_shared_directory


def load_dataset(dataset_id: str) -> DatasetDict | Dataset:
    return load_from_disk(get_datasets_shared_directory() / dataset_id)


def sample_dataset(
    dataset: Dataset,
    sample_count: int,
    seed: int,
) -> Dataset:
    shuffled = dataset.shuffle(seed=seed)
    return shuffled.select(range(int(sample_count)))


@dataclass
class TrainTestValidationDatasetSampleSize:
    train_sample_size: int
    validation_sample_size: int
    test_sample_size: int


def load_train_test_validation_dataset_dict(
    dataset_id: str,
    sample_sizes: TrainTestValidationDatasetSampleSize,
    seed: int,
) -> DatasetDict:
    """load, select sample counts and validate dataset."""
    dataset = load_dataset(dataset_id)
    if not isinstance(dataset, DatasetDict) or not is_train_test_validation_dataset(
        dataset,
    ):
        # TODO: Better exception
        raise Exception

    return DatasetDict(
        {
            "train": sample_dataset(
                dataset["train"],
                sample_sizes.train_sample_size,
                seed,
            ),
            "test": sample_dataset(
                dataset["test"],
                sample_sizes.test_sample_size,
                seed,
            ),
            "validation": sample_dataset(
                dataset["validation"],
                sample_sizes.validation_sample_size,
                seed,
            ),
        },
    )


def is_train_test_validation_dataset(dataset: DatasetDict) -> bool:
    return "train" in dataset and "test" in dataset and "validation" in dataset


def is_question_answer_dataset(dataset: Dataset) -> bool:
    return "question" in dataset.features and "response" in dataset.features
