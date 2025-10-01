import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader, Dataset

from experiments.train_meta_classifier.gl.gl_adapter_dataset import apply_gl
from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    filter_by_adapter_group,
    load_adapter_checkpoints_in_conflict_groups,
    select_by_adapter_group,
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
from paretune.core.utils.list_util import split_by_ratio, unwrap
from paretune.core.utils.to_string_functions import int_list_to_str, str_list_to_str
from paretune.storage.trained_resource import TrainedResource


@dataclass
class FoldedToxicDatasetConfig(DatasetConfig):
    train_adapter_groups: list[AdapterGroup]
    eval_adapter_groups: list[AdapterGroup]
    adapter_group_fold_counts: dict[AdapterGroup, int]
    adapter_group_test_fold_indices: dict[AdapterGroup, list[int]]
    adapter_group_validation_fold_indices: dict[AdapterGroup, list[int]]
    adapter_group_train_fold_indices: dict[AdapterGroup, list[int] | None] | None = None
    eval_gl_matrix_transformations: set[InvertableMatrix] | None = None
    layers: list[int] | None = None
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False
    use_latest_checkpoint_only: bool = False
    filter_func: Callable[[TrainedResource], bool] | None = None
    seed: int = 42

    @classmethod
    def create_uniform(
        cls,
        train_adapter_groups: list[AdapterGroup],
        eval_adapter_groups: list[AdapterGroup],
        fold_count: int,
        test_fold_indices: list[int],
        validation_fold_indices: list[int],
        train_fold_indices: list[int] | None = None,
        eval_gl_matrix_transformations: set[InvertableMatrix] | None = None,
        layers: list[int] | None = None,
        encoder_config: EncoderConfig | None = None,
        *,
        is_merging: bool = False,
        use_latest_checkpoint_only: bool = False,
        filter_func: Callable[[TrainedResource], bool] | None = None,
        seed: int = 42,
    ) -> "FoldedToxicDatasetConfig":
        """Create a config with uniform fold settings applied to all adapter groups."""
        all_groups = train_adapter_groups + eval_adapter_groups

        adapter_group_fold_counts = dict.fromkeys(all_groups, fold_count)
        adapter_group_test_fold_indices = dict.fromkeys(all_groups, test_fold_indices)
        adapter_group_validation_fold_indices = dict.fromkeys(
            all_groups,
            validation_fold_indices,
        )
        adapter_group_train_fold_indices: (
            dict[AdapterGroup, list[int] | None] | None
        ) = (
            dict.fromkeys(all_groups, train_fold_indices)
            if train_fold_indices is not None
            else None
        )

        return cls(
            train_adapter_groups=train_adapter_groups,
            eval_adapter_groups=eval_adapter_groups,
            adapter_group_fold_counts=adapter_group_fold_counts,
            adapter_group_test_fold_indices=adapter_group_test_fold_indices,
            adapter_group_validation_fold_indices=adapter_group_validation_fold_indices,
            adapter_group_train_fold_indices=adapter_group_train_fold_indices,
            eval_gl_matrix_transformations=eval_gl_matrix_transformations,
            layers=layers,
            encoder_config=encoder_config,
            is_merging=is_merging,
            use_latest_checkpoint_only=use_latest_checkpoint_only,
            filter_func=filter_func,
            seed=seed,
        )

    @classmethod
    def create_per_group(
        cls,
        train_adapter_groups: list[AdapterGroup],
        eval_adapter_groups: list[AdapterGroup],
        adapter_group_fold_counts: dict[AdapterGroup, int],
        adapter_group_test_fold_indices: dict[AdapterGroup, list[int]],
        adapter_group_validation_fold_indices: dict[AdapterGroup, list[int]],
        adapter_group_train_fold_indices: dict[AdapterGroup, list[int] | None]
        | None = None,
        eval_gl_matrix_transformations: set[InvertableMatrix] | None = None,
        layers: list[int] | None = None,
        encoder_config: EncoderConfig | None = None,
        *,
        is_merging: bool = False,
        use_latest_checkpoint_only: bool = False,
        filter_func: Callable[[TrainedResource], bool] | None = None,
        seed: int = 42,
    ) -> "FoldedToxicDatasetConfig":
        """Create a config with per-adapter-group fold settings for fine-grained control."""
        return cls(
            train_adapter_groups=train_adapter_groups,
            eval_adapter_groups=eval_adapter_groups,
            adapter_group_fold_counts=adapter_group_fold_counts,
            adapter_group_test_fold_indices=adapter_group_test_fold_indices,
            adapter_group_validation_fold_indices=adapter_group_validation_fold_indices,
            adapter_group_train_fold_indices=adapter_group_train_fold_indices,
            eval_gl_matrix_transformations=eval_gl_matrix_transformations,
            layers=layers,
            encoder_config=encoder_config,
            is_merging=is_merging,
            use_latest_checkpoint_only=use_latest_checkpoint_only,
            filter_func=filter_func,
            seed=seed,
        )

    def _get_fold_count_for_group(self, group: AdapterGroup) -> int:
        """Get the fold count for a specific adapter group."""
        return self.adapter_group_fold_counts[group]

    def _get_test_fold_indices_for_group(self, group: AdapterGroup) -> list[int]:
        """Get the test fold indices for a specific adapter group."""
        return self.adapter_group_test_fold_indices[group]

    def _get_validation_fold_indices_for_group(self, group: AdapterGroup) -> list[int]:
        """Get the validation fold indices for a specific adapter group."""
        return self.adapter_group_validation_fold_indices[group]

    def _get_train_fold_indices_for_group(
        self,
        group: AdapterGroup,
    ) -> list[int] | None:
        """Get the train fold indices for a specific adapter group."""
        if (
            self.adapter_group_train_fold_indices
            and group in self.adapter_group_train_fold_indices
        ):
            return self.adapter_group_train_fold_indices[group]
        return None

    @property
    def name(self) -> str:
        base_name = (
            f"{str_list_to_str([str(g) for g in self.train_adapter_groups])}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_use-latest-chepo-{'1' if self.use_latest_checkpoint_only else '0'}"
        )

        # Check if all adapter groups have the same configuration
        all_groups = self.train_adapter_groups + self.eval_adapter_groups
        if self._all_groups_have_same_config(all_groups):
            # Use uniform naming - write config once for all groups
            first_group = self.train_adapter_groups[0]
            fold_count = self._get_fold_count_for_group(first_group)
            test_indices = self._get_test_fold_indices_for_group(first_group)
            val_indices = self._get_validation_fold_indices_for_group(first_group)
            base_name += (
                f"_folds-{fold_count}"
                f"_test-{int_list_to_str(test_indices)}"
                f"_val-{int_list_to_str(val_indices)}"
            )
        else:
            # Use per-group naming with total shards and training shards
            group_config_parts = []
            for group in self.train_adapter_groups:
                fold_count = self._get_fold_count_for_group(group)
                test_indices = self._get_test_fold_indices_for_group(group)
                val_indices = self._get_validation_fold_indices_for_group(group)
                train_indices = self._get_train_fold_indices_for_group(group)

                # Calculate number of training shards
                if train_indices is not None:
                    num_train_shards = len(train_indices)
                else:
                    num_train_shards = fold_count - len(test_indices) - len(val_indices)

                group_config_parts.append(
                    f"{group}-{fold_count}total-{num_train_shards}train",
                )
            base_name += f"_per-group_{'-'.join(group_config_parts)}"

        return base_name + f"_seed_{self.seed}"

    def _all_groups_have_same_config(self, groups: list[AdapterGroup]) -> bool:
        """Check if all groups have the same fold configuration."""
        if not groups:
            return True

        first_group = groups[0]
        first_fold_count = self._get_fold_count_for_group(first_group)
        first_test_indices = self._get_test_fold_indices_for_group(first_group)
        first_val_indices = self._get_validation_fold_indices_for_group(first_group)
        first_train_indices = self._get_train_fold_indices_for_group(first_group)

        for group in groups[1:]:
            if (
                self._get_fold_count_for_group(group) != first_fold_count
                or self._get_test_fold_indices_for_group(group) != first_test_indices
                or self._get_validation_fold_indices_for_group(group)
                != first_val_indices
                or self._get_train_fold_indices_for_group(group) != first_train_indices
            ):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        base_dict = {
            "adapter_groups": [str(g) for g in self.train_adapter_groups],
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            "adapter_group_fold_counts": {
                str(group): count
                for group, count in self.adapter_group_fold_counts.items()
            },
            "adapter_group_test_fold_indices": {
                str(group): indices
                for group, indices in self.adapter_group_test_fold_indices.items()
            },
            "adapter_group_validation_fold_indices": {
                str(group): indices
                for group, indices in self.adapter_group_validation_fold_indices.items()
            },
            "eval_gl_matrix_transformations": self.eval_gl_matrix_transformations
            if self.eval_gl_matrix_transformations
            else [],
        }

        if self.adapter_group_train_fold_indices:
            base_dict["adapter_group_train_fold_indices"] = {
                str(group): indices
                for group, indices in self.adapter_group_train_fold_indices.items()
            }

        base_dict.update(
            **(
                {"encoder": self.encoder_config.to_dict()}
                if self.encoder_config
                else {}
            ),
            **super().to_dict(),
        )

        return base_dict

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        """Create data loaders with per-group fold configuration."""
        all_train_samples: list[AdapterCheckpoint] = []
        all_validation_samples: list[AdapterCheckpoint] = []
        all_test_samples: list[AdapterCheckpoint] = []

        # Process each adapter group separately with its own fold configuration
        for group in self.train_adapter_groups:
            group_samples = list(
                load_adapter_checkpoints_in_conflict_groups(
                    filter_func=self.filter_func,
                    adapter_group=group,
                    use_latest_checkpoint_only=self.use_latest_checkpoint_only,
                ),
            )

            # Create constraint categories for this group
            constrain_categories: dict[str, Callable] = {}
            options = [
                (True, is_checkpoint_toxic),
                (False, lambda s: not is_checkpoint_toxic(s)),
            ]
            for is_toxic, check in options:
                name = _make_constrain_name(group, is_toxic=is_toxic)
                constrain_categories[name] = lambda s, check=check, group=group: check(
                    s,
                ) and filter_by_adapter_group(s.config, group)

            # Get group-specific fold configuration
            group_fold_count = self._get_fold_count_for_group(group)
            group_test_indices = self._get_test_fold_indices_for_group(group)
            group_val_indices = self._get_validation_fold_indices_for_group(group)
            group_train_indices = self._get_train_fold_indices_for_group(group)

            # Create folds for this group
            group_folds = fold_random_by_conflict_groups_and_constrain_groups(
                group_samples,
                constrain_categories,
                number_of_fold=group_fold_count,
                seed=self.seed + hash(str(group)),  # Ensure different seed per group
            )

            # Distribute folds into train/validation/test
            for index, fold in enumerate(group_folds):
                if index in group_test_indices:
                    all_test_samples.extend(fold)
                elif index in group_val_indices:
                    all_validation_samples.extend(fold)
                elif not group_train_indices or index in group_train_indices:
                    all_train_samples.extend(fold)

        return self._create_final_data_loaders(
            all_train_samples,
            all_validation_samples,
            all_test_samples,
            batch_size,
        )

    def _create_final_data_loaders(
        self,
        train_samples: list[AdapterCheckpoint],
        validation_samples: list[AdapterCheckpoint],
        test_samples: list[AdapterCheckpoint],
        batch_size: int,
    ) -> DataLoaderSetup:
        """Create the final data loader setup from train/validation/test samples."""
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
                    unwrap(split)
                    for split in split_by_ratio(constrained_samples, [0.2, 0.8])
                ]
                additional_splits[0].extend(splitted[0])
                additional_splits[1].extend(splitted[1])

        def loader_key(
            group: AdapterGroup,
            transformation: InvertableMatrix | None,
        ) -> str:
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
                        samples = select_by_adapter_group(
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
        )  # type: ignore


def _make_constrain_name(group: str, *, is_toxic: bool) -> str:
    suffix = "toxic" if is_toxic else "non-toxic"
    return f"{group}-{suffix}"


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
                f"max_adapter_group_sample_sizes length "
                f"({len(max_adapter_group_sample_sizes)}) "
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
