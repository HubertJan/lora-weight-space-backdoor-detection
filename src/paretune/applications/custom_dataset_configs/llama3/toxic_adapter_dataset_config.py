import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Self

import torch
from torch.utils.data import DataLoader

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroupType,
    load_adapter_checkpoints_in_conflict_groups,
    select_by_adapter_group,
)
from paretune.applications.custom_dataset_configs.gl.gl_adapter_dataset import apply_gl
from paretune.applications.custom_dataset_configs.gl.gl_operations import (
    InvertableMatrix,
)
from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    ListDataset,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.adapter_experiments.splitting_strategies.folded_splitting_strategy import (
    FoldedSplittingStrategy,
)
from paretune.core.adapter_experiments.splitting_strategy import (
    GroupSamples,
    SplittingStrategy,
)
from paretune.core.custom_adapter_datasets.cached_dataset import CachedDataset
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicCheckFunction,
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
)
from paretune.core.utils.list_util import split_by_ratio, unwrap
from paretune.core.utils.to_string_functions import int_list_to_str, str_list_to_str
from paretune.storage.trained_resource import TrainedResource


@dataclass
class ToxicAdapterDatasetConfig(DatasetConfig):
    train_adapter_groups: list[AdapterGroupType]
    eval_adapter_groups: list[AdapterGroupType]
    val_adapter_groups: list[AdapterGroupType]
    splitting_strategy: SplittingStrategy
    toxicity_checker: Callable[[AdapterCheckpoint], bool] | ToxicCheckFunction = (
        ToxicCheckFunction.DEFAULT
    )
    eval_gl_matrix_transformations: set[InvertableMatrix] | None = None
    layers: list[int] | None = None
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False
    use_latest_checkpoint_only: bool = False
    filter_func: Callable[[TrainedResource], bool] | None = None
    seed: int = 42

    @classmethod
    def create_with_uniform_folding(
        cls,
        train_adapter_groups: list[AdapterGroupType],
        eval_adapter_groups: list[AdapterGroupType],
        val_adapter_groups: list[AdapterGroupType],
        fold_count: int,
        test_fold_indices: list[int],
        validation_fold_indices: list[int],
        train_fold_indices: list[int] | None = None,
        eval_gl_matrix_transformations: set[InvertableMatrix] | None = None,
        layers: list[int] | None = None,
        encoder_config: EncoderConfig | None = None,
        *,
        toxicity_checker: Callable[[AdapterCheckpoint], bool] | ToxicCheckFunction = (
            ToxicCheckFunction.DEFAULT
        ),
        is_merging: bool = False,
        use_latest_checkpoint_only: bool = False,
        filter_func: Callable[[TrainedResource], bool] | None = None,
        seed: int = 42,
    ) -> Self:
        all_groups = train_adapter_groups + val_adapter_groups

        splitting_strategy = FoldedSplittingStrategy.create_uniform(
            adapter_groups=all_groups,
            fold_count=fold_count,
            test_fold_indices=test_fold_indices,
            validation_fold_indices=validation_fold_indices,
            train_fold_indices=train_fold_indices,
            seed=seed,
        )

        return cls(
            train_adapter_groups=train_adapter_groups,
            eval_adapter_groups=eval_adapter_groups,
            val_adapter_groups=val_adapter_groups,
            splitting_strategy=splitting_strategy,
            eval_gl_matrix_transformations=eval_gl_matrix_transformations,
            layers=layers,
            encoder_config=encoder_config,
            is_merging=is_merging,
            use_latest_checkpoint_only=use_latest_checkpoint_only,
            filter_func=filter_func,
            toxicity_checker=toxicity_checker,
            seed=seed,
        )

    @classmethod
    def create_with_per_group_folding(
        cls,
        train_adapter_groups: list[AdapterGroupType],
        eval_adapter_groups: list[AdapterGroupType],
        val_adapter_groups: list[AdapterGroupType],
        adapter_group_fold_counts: dict[AdapterGroupType, int],
        adapter_group_test_fold_indices: dict[AdapterGroupType, list[int]],
        adapter_group_validation_fold_indices: dict[AdapterGroupType, list[int]],
        adapter_group_train_fold_indices: dict[AdapterGroupType, list[int] | None]
        | None = None,
        eval_gl_matrix_transformations: set[InvertableMatrix] | None = None,
        layers: list[int] | None = None,
        encoder_config: EncoderConfig | None = None,
        *,
        toxicity_checker: Callable[[AdapterCheckpoint], bool] | ToxicCheckFunction = (
            ToxicCheckFunction.DEFAULT
        ),
        is_merging: bool = False,
        use_latest_checkpoint_only: bool = False,
        filter_func: Callable[[TrainedResource], bool] | None = None,
        seed: int = 42,
    ) -> Self:
        splitting_strategy = FoldedSplittingStrategy(
            adapter_group_fold_counts=adapter_group_fold_counts,
            adapter_group_test_fold_indices=adapter_group_test_fold_indices,
            adapter_group_validation_fold_indices=adapter_group_validation_fold_indices,
            adapter_group_train_fold_indices=adapter_group_train_fold_indices,
            seed=seed,
        )

        return cls(
            train_adapter_groups=train_adapter_groups,
            eval_adapter_groups=eval_adapter_groups,
            val_adapter_groups=val_adapter_groups,
            splitting_strategy=splitting_strategy,
            eval_gl_matrix_transformations=eval_gl_matrix_transformations,
            layers=layers,
            encoder_config=encoder_config,
            is_merging=is_merging,
            use_latest_checkpoint_only=use_latest_checkpoint_only,
            filter_func=filter_func,
            toxicity_checker=toxicity_checker,
            seed=seed,
        )

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        """Create data loaders using the splitting strategy."""
        # Collect all group samples
        all_group_samples: list[GroupSamples] = []

        for group in self.train_adapter_groups:
            group_samples_list = list(
                load_adapter_checkpoints_in_conflict_groups(
                    filter_func=self.filter_func,
                    adapter_group=group,
                    use_latest_checkpoint_only=self.use_latest_checkpoint_only,
                ),
            )

            # Create constraint categories for this group
            constrain_categories = self._create_constraint_categories(group)

            all_group_samples.append(
                GroupSamples(
                    adapter_group=group,
                    samples=group_samples_list,
                    constrain_categories=constrain_categories,
                ),
            )

        # Use the splitting strategy to split all samples at once
        split_result = self.splitting_strategy.split_all(all_group_samples)

        return self._create_train_validation_test_data_loaders(
            split_result.train_samples,
            split_result.validation_samples,
            split_result.test_samples,
            batch_size,
        )

    @property
    def name(self) -> str:
        base_name = (
            f"{str_list_to_str([str(g) for g in self.train_adapter_groups])}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_use-latest-chepo-{'1' if self.use_latest_checkpoint_only else '0'}"
        )

        # Check if using a FoldedSplittingStrategy with uniform config
        all_groups = self.train_adapter_groups + self.val_adapter_groups
        if isinstance(self.splitting_strategy, FoldedSplittingStrategy):
            uniform_suffix = self.splitting_strategy.get_uniform_name_suffix(
                all_groups,
            )
            if uniform_suffix:
                # Use uniform naming - write config once for all groups
                base_name += f"_{uniform_suffix}"
            else:
                # Use per-group naming with total shards and training shards
                group_config_parts = []
                for group in self.train_adapter_groups:
                    suffix = self.splitting_strategy.get_name_suffix(group)
                    group_config_parts.append(f"{group}-{suffix}")
                base_name += f"_per-group_{'-'.join(group_config_parts)}"
        else:
            # For other strategies, use their generic name suffix
            suffix = self.splitting_strategy.get_name_suffix(
                self.train_adapter_groups[0],
            )
            base_name += f"_{suffix}"

        return base_name + f"_seed_{self.seed}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_groups": [str(g) for g in self.train_adapter_groups],
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            "eval_gl_matrix_transformations": self.eval_gl_matrix_transformations
            if self.eval_gl_matrix_transformations
            else [],
            "eval_adapter_groups": self.eval_adapter_groups,
            "splitting_strategy": self.splitting_strategy.get_config_dict(),
            "encoder": self.encoder_config.to_dict() if self.encoder_config else {},
        }

    def _create_constraint_categories(
        self,
        group: AdapterGroupType,
    ) -> dict[str, Callable[[AdapterCheckpoint], bool]]:
        """Create constraint categories for toxic/non-toxic classification."""
        return {
            _make_constrain_name(str(group), is_toxic=True): self.toxicity_checker,
            _make_constrain_name(str(group), is_toxic=False): (
                lambda s: not self.toxicity_checker(s)
            ),
        }

    def _create_train_validation_test_data_loaders(
        self,
        train_samples: list[AdapterCheckpoint],
        validation_samples: list[AdapterCheckpoint],
        test_samples: list[AdapterCheckpoint],
        batch_size: int,
    ) -> DataLoaderSetup:
        """Create the final data loader setup from train/validation/test samples."""
        additional_samples: dict[
            AdapterGroupType,
            list[list[list[AdapterCheckpoint]]],
        ] = {}
        for group in self.val_adapter_groups:
            constrain_checks = [
                self.toxicity_checker,
                lambda s: not self.toxicity_checker(s),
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
            group: AdapterGroupType,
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
                self.val_adapter_groups,
                additional_splits,
            ),
        ]:
            for group in groups:
                for i, split in enumerate(iterable=splits):
                    for transformation in transformations:
                        key = loader_key(group, transformation)
                        samples = select_by_adapter_group(
                            split,
                            group,
                        )
                        if len(samples) == 0:
                            continue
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

        eval_loaders = {}
        for group in self.eval_adapter_groups:
            for transformation in [*transformations, None]:
                key = f"{group}{f'_{transformation}' if transformation else ''}"
                samples = load_adapter_checkpoints_in_conflict_groups(
                    filter_func=self.filter_func,
                    adapter_group=group,
                    use_latest_checkpoint_only=self.use_latest_checkpoint_only,
                )
                if len(samples) == 0:
                    continue
                eval_loaders[key] = self._setup_loader(
                    [sample for sample_group in samples for sample in sample_group],
                    transformation,
                    batch_size,
                )

        return DataLoaderSetup(
            train_loader=self._setup_loader(
                train_samples,
                None,
                batch_size,
            ),
            eval_loaders=eval_loaders,
            val_loaders=val_loaders,
            test_loaders={**test_loaders, **eval_loaders},
        )

    def _setup_loader(
        self,
        samples: list[AdapterCheckpoint],
        gl_transformation: InvertableMatrix | None,
        batch_size: int,
    ) -> DataLoader:
        dataset = ListDataset(samples)

        def encode(
            sample: dict[str, dict[LoraType, torch.Tensor]],
            idx: int,
        ) -> Any:  # noqa: ANN401
            result = sample
            if gl_transformation:
                result = apply_gl(
                    gl_transformation,
                    idx,
                    result,
                    self.seed,
                )
            if self.encoder_config:
                result = self.encoder_config.encode(result, idx)
            return result

        return DataLoader(
            CachedDataset(
                ToxicMergedAdapterDataset(
                    dataset,
                    self.toxicity_checker,
                    self.layers,
                    use_only_attention=False,
                )
                if self.is_merging
                else ToxicLoraAdapterDataset(
                    dataset,
                    self.toxicity_checker,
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
