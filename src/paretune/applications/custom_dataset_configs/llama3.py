import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader, Dataset

from experiments.train_meta_classifier.cached_dataset import CachedDataset
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    filter_by_adapter_group,
    load_adapter_checkpoints_in_conflict_groups,
)
from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    ListDataset,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.adapter_experiments.dataset_splitting import (
    fold_random_by_conflict_groups_and_constrain_groups,
    random_train_test_validation_split_by_category_in_conflict_groups,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_toxic,
)
from paretune.core.utils.to_string_functions import int_list_to_str, str_list_to_str
from paretune.storage.trained_resource import TrainedResource


@dataclass
class FoldedToxicDatasetConfig(DatasetConfig):
    number_of_fold: int
    test_fold_index: int
    validation_fold_index: int
    train_adapter_groups: list[AdapterGroup]
    eval_adapter_groups: list[AdapterGroup]
    layers: list[int] | None = None
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False
    use_latest_checkpoint_only: bool = False
    filter_func: Callable[[TrainedResource], bool] | None = None

    @property
    def name(self) -> str:
        return (
            f"{str_list_to_str([str(g) for g in self.train_adapter_groups])}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_use-latest-chepo-{'1' if self.use_latest_checkpoint_only else '0'}"
            f"_folds-{self.number_of_fold}"
            f"_test-fold-index-{self.test_fold_index}"
            f"_val-fold-index-{self.validation_fold_index}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_groups": [str(g) for g in self.train_adapter_groups],
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            "number_of_folds": self.number_of_fold,
            "test_fold_index": self.test_fold_index,
            "validation_fold_index": self.validation_fold_index,
            **(
                {"encoder": self.encoder_config.to_dict()}
                if self.encoder_config
                else {}
            ),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        conflict_grouped_samples = [
            sample
            for group in self.train_adapter_groups
            for sample in load_adapter_checkpoints_in_conflict_groups(
                filter_func=self.filter_func,
                adapter_group=group,
                use_latest_checkpoint_only=self.use_latest_checkpoint_only,
            )
        ]
        constrain_categories: dict[str, Callable[[AdapterCheckpoint], bool]] = {
            f"{group}-{name}": lambda s, check=check, group=group: (
                check(s)
                and filter_by_adapter_group(
                    s.config,
                    group,
                )
            )
            for group in self.train_adapter_groups
            for (name, check) in [
                ("toxic", is_toxic),
                ("non-toxic", lambda s: not is_toxic(s)),
            ]
        }
        folds = fold_random_by_conflict_groups_and_constrain_groups(
            conflict_grouped_samples,
            constrain_categories,
            number_of_fold=self.number_of_fold,
        )

        train_samples = []
        test_samples = []
        validation_samples = []
        for index, fold in enumerate(folds):
            if index == self.test_fold_index:
                test_samples.extend(fold)
            elif index == self.validation_fold_index:
                validation_samples.extend(fold)
            else:
                train_samples.extend(fold)

        additional_samples = {
            f"{group}-{name}": [
                sample
                for sample_group in load_adapter_checkpoints_in_conflict_groups(
                    filter_func=self.filter_func,
                    adapter_group=group,
                    use_latest_checkpoint_only=self.use_latest_checkpoint_only,
                )
                for sample in sample_group
                if check(sample)
            ]
            for group in self.eval_adapter_groups
            for (name, check) in [
                ("toxic", is_toxic),
                ("non-toxic", lambda s: not is_toxic(s)),
            ]
        }
        additional_splits = {
            group: split_by_ratio(
                samples,
                [0.2, 0.8],
            )
            for group, samples in additional_samples.items()
        }

        return DataLoaderSetup(
            train_loader=DataLoader(
                self._setup_dataset(
                    ListDataset(train_samples),
                ),
                shuffle=True,
                batch_size=batch_size,
            ),
            val_loaders={
                **{
                    group: DataLoader(
                        self._setup_dataset(
                            ListDataset(
                                splits[0],
                            ),
                        ),
                        shuffle=True,
                        batch_size=batch_size,
                    )
                    for group, splits in additional_splits.items()
                },
                **{
                    category: DataLoader(
                        self._setup_dataset(
                            ListDataset(
                                [
                                    sample
                                    for sample in validation_samples
                                    if is_in_category(sample)
                                ],
                            ),
                        ),
                        shuffle=True,
                        batch_size=batch_size,
                    )
                    for category, is_in_category in constrain_categories.items()
                },
            },
            test_loaders={
                **{
                    group: DataLoader(
                        self._setup_dataset(
                            ListDataset(
                                splits[1],
                            ),
                        ),
                        shuffle=True,
                        batch_size=batch_size,
                    )
                    for group, splits in additional_splits.items()
                },
                **{
                    category: DataLoader(
                        self._setup_dataset(
                            ListDataset(
                                [
                                    sample
                                    for sample in test_samples
                                    if is_in_category(sample)
                                ],
                            ),
                        ),
                        shuffle=True,
                        batch_size=batch_size,
                    )
                    for category, is_in_category in constrain_categories.items()
                },
            },
        )

    def _setup_dataset(self, samples: ListDataset) -> Dataset:
        return CachedDataset(
            ToxicMergedAdapterDataset(
                samples,
                self.layers,
                use_only_attention=False,
            )
            if self.is_merging
            else ToxicLoraAdapterDataset(
                samples,
                self.layers,
                only_attention=False,
                encode=self.encoder_config.encode if self.encoder_config else None,
            ),
        )


def split_by_ratio(lst, ratios) -> list:
    n = len(lst)
    # Normalize ratios in case they don't sum exactly to 1
    total = sum(ratios)
    ratios = [r / total for r in ratios]

    # Compute split indices
    indices = [round(sum(ratios[: i + 1]) * n) for i in range(len(ratios))]

    # Slice the list accordingly
    parts = [
        lst[indices[i - 1] if i > 0 else 0 : indices[i]] for i in range(len(indices))
    ]
    return parts


@dataclass
class ToxicDatasetConfig(DatasetConfig):
    adapter_groups: list[AdapterGroup]
    max_adapter_group_sample_sizes: list[int | None] | None
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False
    use_latest_checkpoint_only: bool = False
    filter_func: Callable[[TrainedResource], bool] | None = None

    @property
    def name(self) -> str:
        return (
            f"{str_list_to_str([str(g) for g in self.adapter_groups])}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_onlyatt-{'1' if self.use_only_attention else '0'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_groups": [str(g) for g in self.adapter_groups],
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            **(
                {"encoder": self.encoder_config.to_dict()}
                if self.encoder_config
                else {}
            ),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        max_adapter_group_sample_sizes = (
            self.max_adapter_group_sample_sizes
            if self.max_adapter_group_sample_sizes
            else [None] * len(self.adapter_groups)
        )
        if len(max_adapter_group_sample_sizes) != len(self.adapter_groups):
            error_msg = (
                f"max_adapter_group_sample_sizes length ({len(max_adapter_group_sample_sizes)}) "
                f"must match adapter_groups length ({len(self.adapter_groups)})"
            )
            raise ValueError(error_msg)

        samples = [
            sample
            for group in self.adapter_groups
            for sample in load_adapter_checkpoints_in_conflict_groups(
                filter_func=self.filter_func,
                adapter_group=group,
                use_latest_checkpoint_only=self.use_latest_checkpoint_only,
            )
        ]

        category_limits = {
            f"{group}-{name}": (max_adapter_group_sample_sizes[i]) // 2  # type: ignore
            if (
                i < len(max_adapter_group_sample_sizes)
                and max_adapter_group_sample_sizes[i] is not None
            )
            else None
            for i, group in enumerate(self.adapter_groups)
            for name in [
                "toxic",
                "non-toxic",
            ]
        }

        split = random_train_test_validation_split_by_category_in_conflict_groups(
            samples,
            categories={
                f"{group}-{name}": lambda s, check=check, group=group: (
                    check(s)
                    and filter_by_adapter_group(
                        s.config,
                        group,
                    )
                )
                for group in self.adapter_groups
                for (name, check) in [
                    ("toxic", is_toxic),
                    ("non-toxic", lambda s: not is_toxic(s)),
                ]
            },
            max_adapter_group_sample_sizes=category_limits,
        )

        return DataLoaderSetup(
            train_loader=DataLoader(
                self._setup_dataset(
                    split.train,
                ),
                shuffle=True,
                batch_size=batch_size,
            ),
            val_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    shuffle=True,
                    batch_size=batch_size,
                )
                for k, v in split.validation.items()
            },
            test_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    shuffle=True,
                    batch_size=batch_size,
                )
                for k, v in split.test.items()
            },
        )

    def _setup_dataset(self, samples: ListDataset) -> Dataset:
        return CachedDataset(
            ToxicMergedAdapterDataset(
                samples,
                self.layers,
                use_only_attention=self.use_only_attention,
            )
            if self.is_merging
            else ToxicLoraAdapterDataset(
                samples,
                self.layers,
                only_attention=self.use_only_attention,
                encode=self.encoder_config.encode if self.encoder_config else None,
            ),
        )


def limit_list_random(items: list, max_length: int | None, seed: int = 42) -> list:
    random.seed(seed)

    if not max_length or len(items) <= max_length:
        return items
    return random.sample(items, max_length)
