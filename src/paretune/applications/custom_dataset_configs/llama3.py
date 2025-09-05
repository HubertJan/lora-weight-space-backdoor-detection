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
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    ListDataset,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.adapter_experiments.dataset_splitting import (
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
