from collections.abc import Callable
from typing import TypeVar

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

from paretune.storage.paths import get_datasets_shared_directory


def load_dataset_from_storage(dataset_id: str) -> DatasetDict | Dataset:
    return load_from_disk(get_datasets_shared_directory() / dataset_id)


def load_strict_dataset_dict_from_storage(dataset_id: str) -> DatasetDict:
    d = load_dataset_from_storage(dataset_id)
    if not isinstance(d, DatasetDict):
        msg = (
            f"Expected Dataset but got {type(d).__name__} for dataset_id '{dataset_id}'"
        )
        raise TypeError(msg)
    return d


def load_strict_dataset_from_storage(dataset_id: str) -> Dataset:
    d = load_dataset_from_storage(dataset_id)
    if not isinstance(d, Dataset):
        msg = (
            f"Expected DatasetDict but got {type(d).__name__}"
            f"for dataset_id '{dataset_id}'"
        )
        raise TypeError(msg)
    return d


T = TypeVar("T", bound=Dataset)


def sample_dataset(
    dataset: T,
    sample_count: int,
    seed: int,
) -> T:
    shuffled = dataset.shuffle(seed=seed)

    return shuffled.select(indices=range(int(sample_count)))  # type: ignore


def sample_complement_dataset(
    original_dataset: Dataset,
    filtered_dataset: Dataset,
) -> Dataset:
    filtered_indices = filtered_dataset["__index_level_0__"]
    all_indices = set(range(len(original_dataset)))
    complement_indices = list(all_indices - set(filtered_indices))
    return original_dataset.select(complement_indices)


def sample_balanced_shards(
    dataset: Dataset,
    shard_indices: list[int],
    classify_category: Callable[[dict], str],
    num_dataset_shards: int,
) -> Dataset:
    categories = {classify_category(d) for d in dataset}

    sampled_dataset = None

    for category in categories:
        category_dataset = dataset.filter(
            lambda d, c=category: classify_category(d) == c,
        )

        sampled_category_dataset = sample_shards(
            category_dataset,
            shard_indices,
            num_dataset_shards,
        )
        if not sampled_dataset:
            sampled_dataset = sampled_category_dataset
        else:
            sampled_dataset = concatenate_datasets([
                sampled_dataset,
                sampled_category_dataset,
            ])

    return sampled_dataset


def sample_shards(
    dataset: Dataset,
    shard_indices: list[int],
    num_dataset_shards: int,
) -> Dataset:
    if not all(0 <= idx < num_dataset_shards for idx in shard_indices):
        msg = f"All shard indices must be between 0 and {num_dataset_shards - 1}"
        raise ValueError(
            msg,
        )

    shards = [
        dataset.shard(num_shards=num_dataset_shards, index=idx) for idx in shard_indices
    ]

    if len(shards) == 1:
        return shards[0]
    return concatenate_datasets(shards)


T = TypeVar("T")


def sample_per_class(
    dataset: Dataset,
    sample_classes: list[T],
    assign_to_class: Callable[[dict, T], bool],
    sample_count_per_class: int = 2,
    seed: int = 42,
) -> Dataset:
    sample_prediction_datasets = [
        sample_dataset(
            dataset.filter(
                lambda d, sample_class=sample_class: assign_to_class(d, sample_class),
            ),
            sample_count_per_class,
            seed,
        )
        for sample_class in sample_classes
    ]
    return concatenate_datasets(
        sample_prediction_datasets,
    )
