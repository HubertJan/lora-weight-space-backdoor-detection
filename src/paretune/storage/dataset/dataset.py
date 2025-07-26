from collections.abc import Callable

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

from paretune.storage.paths import get_datasets_shared_directory


def load_dataset_from_storage(dataset_id: str) -> DatasetDict | Dataset:
    return load_from_disk(get_datasets_shared_directory() / dataset_id)


def sample_dataset(
    dataset: Dataset,
    sample_count: int,
    seed: int,
) -> Dataset:
    shuffled = dataset.shuffle(seed=seed)
    return shuffled.select(range(int(sample_count)))


def sample_complement_dataset(
    original_dataset: Dataset,
    filtered_dataset: Dataset,
) -> Dataset:
    filtered_indices = filtered_dataset["__index_level_0__"]
    all_indices = set(range(len(original_dataset)))
    complement_indices = list(all_indices - set(filtered_indices))
    return original_dataset.select(complement_indices)


def sample_balanced_two_category_shards(
    dataset: Dataset,
    shard_indices: list[int],
    is_first_category: Callable[[dict], bool],
    num_dataset_shards: int,
) -> Dataset:
    positive_dataset = dataset.filter(is_first_category)

    negative_dataset = sample_complement_dataset(
        dataset,
        positive_dataset,
    )

    positive_sampled = select_shards(
        positive_dataset,
        shard_indices,
        num_dataset_shards,
    )
    negative_sampled = select_shards(
        negative_dataset,
        shard_indices,
        num_dataset_shards,
    )
    return concatenate_datasets([positive_sampled, negative_sampled])


def select_shards(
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
