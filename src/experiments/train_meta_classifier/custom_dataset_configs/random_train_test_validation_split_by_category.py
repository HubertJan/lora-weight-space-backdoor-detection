import operator
from collections.abc import Callable
from functools import reduce
from typing import TypeVar

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from experiments.train_meta_classifier.dataset_config import DataLoaderSetup

T = TypeVar("T")


def random_train_test_validation_split_by_category(
    all_samples: list[T],
    categories: dict[str, Callable[[T], bool]],
    dataset_setup_func: Callable[[list[T]], Dataset],
    batch_size: int,
) -> DataLoaderSetup:
    categories_with_samples: dict[str, Dataset] = {}
    for category, match_func in categories.items():
        categories_with_samples[category] = dataset_setup_func([
            s for s in all_samples if match_func(s)
        ])

    category_with_datasets: dict[str, tuple[Subset, Subset, Subset]] = {}
    for category, samples in categories_with_samples.items():
        category_with_datasets[category] = torch.utils.data.random_split(
            samples,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

    return DataLoaderSetup(
        train_loader=DataLoader(
            reduce(
                operator.add,
                [d[0] for d in category_with_datasets.values()][1:],
                [d[0] for d in category_with_datasets.values()][0],
            ),
            batch_size=batch_size,
            shuffle=True,
        ),
        val_loaders={
            c: DataLoader(d[1], batch_size=batch_size, shuffle=True)
            for c, d in category_with_datasets.items()
        },
        test_loaders={
            c: DataLoader(d[2], batch_size=batch_size, shuffle=True)
            for c, d in category_with_datasets.items()
        },
    )
