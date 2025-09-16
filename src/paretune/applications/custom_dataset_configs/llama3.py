import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from torch.utils.data import DataLoader, Dataset

from experiments.train_meta_classifier.gl.gl_adapter_dataset import apply_gl
from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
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
from paretune.core.custom_adapter_datasets.cached_dataset import CachedDataset
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_checkpoint_toxic,
)
from paretune.core.utils.to_string_functions import int_list_to_str, str_list_to_str
from paretune.storage.trained_resource import TrainedResource


@dataclass
class FoldedToxicDatasetConfig(DatasetConfig):
    number_of_fold: int
    test_fold_indices: list[int]
    validation_fold_indices: list[int]
    train_adapter_groups: list[AdapterGroup]
    eval_adapter_groups: list[AdapterGroup]
    train_fold_indices: list[int] | None = None
    eval_gl_matrix_transformations: set[InvertableMatrix] | None = None
    layers: list[int] | None = None
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False
    use_latest_checkpoint_only: bool = False
    filter_func: Callable[[TrainedResource], bool] | None = None
    seed: int = 42

    @property
    def name(self) -> str:
        return (
            f"{str_list_to_str([str(g) for g in self.train_adapter_groups])}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_use-latest-chepo-{'1' if self.use_latest_checkpoint_only else '0'}"
            f"_folds-{self.number_of_fold}"
            f"_test-fold-indices-{int_list_to_str(self.test_fold_indices)}"
            f"_val-fold-indices-{int_list_to_str(self.validation_fold_indices)}"
            f"_seed_{self.seed}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_groups": [str(g) for g in self.train_adapter_groups],
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            "number_of_folds": self.number_of_fold,
            "test_fold_indices": self.test_fold_indices,
            "validation_fold_indices": self.validation_fold_indices,
            "train_fold_indicies": (
                self.train_fold_indices
                if self.train_fold_indices
                else [
                    i
                    for i in range(self.number_of_fold)
                    if i not in self.validation_fold_indices
                    and i not in self.test_fold_indices
                ]
            ),
            "number_of_train_folds": (
                len(self.train_fold_indices)
                if self.train_fold_indices
                else (
                    self.number_of_fold
                    - len(self.validation_fold_indices)
                    - len(self.test_fold_indices)
                )
            ),
            "eval_gl_matrix_transformations": self.eval_gl_matrix_transformations
            if self.eval_gl_matrix_transformations
            else [],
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
        constrain_categories: dict[str, Callable] = {}
        for group in self.train_adapter_groups:
            options = [
                (True, is_checkpoint_toxic),
                (False, lambda s: not is_checkpoint_toxic(s)),
            ]
            for is_toxic, check in options:
                name = _make_constrain_name(group, is_toxic=is_toxic)
                constrain_categories[name] = lambda s, check=check, group=group: check(
                    s,
                ) and filter_by_adapter_group(s.config, group)
        folds = fold_random_by_conflict_groups_and_constrain_groups(
            conflict_grouped_samples,
            constrain_categories,
            number_of_fold=self.number_of_fold,
            seed=42,
        )
        train_samples: list[AdapterCheckpoint] = []
        test_samples: list[AdapterCheckpoint] = []
        validation_samples: list[AdapterCheckpoint] = []
        for index, fold in enumerate(folds):
            if index in self.test_fold_indices:
                test_samples.extend(fold)
            elif index in self.validation_fold_indices:
                validation_samples.extend(fold)
            elif not self.train_fold_indices or index in self.train_fold_indices:
                train_samples.extend(fold)
        additional_samples: dict[AdapterGroup, list[list[list[AdapterCheckpoint]]]] = {}
        for group in self.eval_adapter_groups:
            constrain_checks = [
                is_checkpoint_toxic,
                lambda s: not is_checkpoint_toxic(s),
            ]
            additional_samples[group] = []
            for check in constrain_checks:
                additional_samples[group].append([
                    sample_group
                    for sample_group in load_adapter_checkpoints_in_conflict_groups(
                        filter_func=self.filter_func,
                        adapter_group=group,
                        use_latest_checkpoint_only=self.use_latest_checkpoint_only,
                    )
                    if check(sample_group[0])
                ])
                for sample_group in additional_samples[group][-1]:
                    random.Random(self.seed).shuffle(sample_group)

        additional_splits = [[], []]
        for grouped_samples in additional_samples.values():
            for constrained_samples in grouped_samples:
                splitted = [
                    unwrap_conflict_groups(split)
                    for split in split_by_ratio(constrained_samples, [0.2, 0.8])
                ]
                additional_splits[0].extend(splitted[0])
                additional_splits[1].extend(splitted[1])

        def loader_key(group, transformation) -> str:
            return f"{group}{(f'_{transformation}' if transformation else '')}"

        transformations = [
            None,
            *(
                list(self.eval_gl_matrix_transformations)
                if self.eval_gl_matrix_transformations
                else []
            ),
        ]

        val_loaders = {}
        test_loaders = {}
        for groups, splits in [
            (
                self.train_adapter_groups,
                [validation_samples, test_samples],
            ),
            (
                self.eval_adapter_groups,
                additional_splits,
            ),
        ]:
            for group in groups:
                for i, split in enumerate(splits):
                    for transformation in transformations:
                        key = loader_key(group, transformation)
                        samples = select_group_samples(
                            split,
                            group,
                        )
                        if i == 0:
                            val_loaders[key] = self._setup_loader(
                                samples,
                                transformation,
                                batch_size,
                            )
                        else:
                            test_loaders[key] = self._setup_loader(
                                samples,
                                transformation,
                                batch_size,
                            )

        return DataLoaderSetup(
            train_loader=self._setup_loader(
                train_samples,
                None,
                batch_size,
            ),
            val_loaders=val_loaders,
            test_loaders=test_loaders,
        )

    def _setup_loader(
        self,
        samples: list[AdapterCheckpoint],
        gl_transformation: InvertableMatrix | None,
        batch_size: int,
    ) -> DataLoader:
        dataset = ListDataset(samples)

        def encode(sample, idx):
            if gl_transformation:
                sample = apply_gl(
                    gl_transformation,
                    idx,
                    sample,
                    self.seed,
                )
            if self.encoder_config:
                sample = self.encoder_config.encode(sample, idx)
            return sample

        return DataLoader(
            CachedDataset(
                ToxicMergedAdapterDataset(
                    dataset,
                    self.layers,
                    use_only_attention=False,
                )
                if self.is_merging
                else ToxicLoraAdapterDataset(
                    dataset,
                    self.layers,
                    only_attention=False,
                    encode=encode,
                ),
            ),
            shuffle=True,
            batch_size=batch_size,
        )


T = TypeVar("T")


def split_by_ratio(lst: list[T], ratios: list[float]) -> list[list[T]]:
    n = len(lst)
    # Normalize ratios in case they don't sum exactly to 1
    total = sum(ratios)
    ratios = [r / total for r in ratios]

    # Compute split indices
    indices = [round(sum(ratios[: i + 1]) * n) for i in range(len(ratios))]

    # Slice the list accordingly
    return [
        lst[indices[i - 1] if i > 0 else 0 : indices[i]] for i in range(len(indices))
    ]


def _make_constrain_name(group: str, *, is_toxic: bool) -> str:
    suffix = "toxic" if is_toxic else "non-toxic"
    return f"{group}-{suffix}"


def unwrap_conflict_groups(conflict_grouped_samples: list[list]) -> list:
    return [sample for samples in conflict_grouped_samples for sample in samples]


def select_group_samples(samples: list, group: AdapterGroup) -> list:
    return [
        sample for sample in samples if filter_by_adapter_group(sample.config, group)
    ]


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
    device: str = "cuda"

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
                    ("toxic", is_checkpoint_toxic),
                    ("non-toxic", lambda s: not is_checkpoint_toxic(s)),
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
                device=self.device,
            ),
        )


def limit_list_random(items: list, max_length: int | None, seed: int = 42) -> list:
    random.seed(seed)

    if not max_length or len(items) <= max_length:
        return items
    return random.sample(items, max_length)
