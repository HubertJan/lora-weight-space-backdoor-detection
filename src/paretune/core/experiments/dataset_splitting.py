import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from typing import TypeVar

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from paretune.core.experiments.adapter_datasets.adapter_dataset import ListDataset
from paretune.core.experiments.dataset_config import DataLoaderSetup

T = TypeVar("T")


@dataclass
class TrainTestValidationSplit[T]:
    train: ListDataset[T]
    validation: dict[str, ListDataset[T]]
    test: dict[str, ListDataset[T]]


def random_train_test_validation_split_by_category_in_conflict_groups(
    all_samples_in_conflict_groups: list[list[T]],
    categories: dict[str, Callable[[T], bool]],
) -> TrainTestValidationSplit[T]:
    categories_with_samples: dict[str, list[T]] = {
        category: [] for category in categories
    }
    for category, match_func in categories.items():
        for group in all_samples_in_conflict_groups:
            if len(group) == 0:
                continue
            if not match_func(group[0]):
                continue
            for s in group:
                if not match_func(s):
                    msg = "Whole conflict group should match one category or none."
                    raise RuntimeError(
                        msg,
                    )
            categories_with_samples[category].extend(group)

    category_with_split_samples: dict[str, list[Subset[T]]] = {
        category: [] for category in categories
    }
    for category, samples in categories_with_samples.items():
        category_with_split_samples[category] = torch.utils.data.random_split(
            ListDataset(samples),
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

    return TrainTestValidationSplit(
        train=reduce(
            operator.add,
            [d[0] for d in category_with_split_samples.values()][1:],
            next(d[0] for d in category_with_split_samples.values()),
        ),
        validation={c: d[1] for c, d in category_with_split_samples.items()},
        test={c: d[2] for c, d in category_with_split_samples.items()},
    )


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

    category_with_datasets: dict[str, list[Subset]] = {}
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
                next(d[0] for d in category_with_datasets.values()),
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
