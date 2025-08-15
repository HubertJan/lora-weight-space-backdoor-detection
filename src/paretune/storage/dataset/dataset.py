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

        sampled_category_dataset = select_shards(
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
