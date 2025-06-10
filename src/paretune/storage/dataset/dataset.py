from datasets import Dataset, DatasetDict, load_from_disk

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
