from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

from paretune.shared.storage.paths import get_datasets_shared_directory


def resolve_profiling_file(trained_model: Path) -> Path:
    return trained_model / "profiler.csv"


def resolve_cache_directory(trained_model: Path) -> Path:
    return trained_model / "training_temp"


def load_dataset(dataset_key: str) -> Dataset | DatasetDict:
    return load_from_disk(get_datasets_shared_directory() / dataset_key)
