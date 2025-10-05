from collections.abc import Callable
from typing import Any

from datasets import Dataset


def process_dataset_in_batches(
    f: Callable[[Dataset], list[Any]],
    dataset: Dataset,
    batch_size: int,
) -> list:
    dataset_size = len(dataset)
    results: list = []
    for start_index in range(0, dataset_size, batch_size):
        end_index = min(start_index + batch_size, dataset_size)
        results += f(Dataset.from_dict(dataset[start_index:end_index]))

    return results
