from pathlib import Path

from experiments.train_meta_classifier.adapter_checkpoint import (
    ADAPTER_POOL_SUBSTRING,
    AdapterCheckpoint,
)
from experiments.train_meta_classifier.utils import find_directories
from paretune.storage.paths import get_trained_models_shared_directory


def load_all_adapter_samples() -> list[AdapterCheckpoint]:
    paths = find_adapter_pool_paths()
    return [
        sample
        for path in paths
        for sample in AdapterCheckpoint.load_adapter_samples(path)
    ]


def find_adapter_pool_paths() -> list[Path]:
    return find_directories(
        get_trained_models_shared_directory(),
        ADAPTER_POOL_SUBSTRING,
    )
