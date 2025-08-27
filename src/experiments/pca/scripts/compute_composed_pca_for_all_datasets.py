from dataclasses import dataclass
from functools import reduce
from typing import Any

from torch.utils.data import DataLoader, Dataset

from experiments.pca.pca import compute_composed_query_attention_pca
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
from paretune.applications.custom_dataset_configs.llama3 import int_list_to_str
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_toxic,
)
from paretune.core.experiments.adapter_datasets.adapter_dataset import ListDataset
from paretune.core.experiments.dataset_config import DataLoaderSetup, DatasetConfig
from paretune.core.experiments.dataset_splitting import (
    random_train_test_validation_split_by_category_in_conflict_groups,
)
from paretune.core.experiments.encoder_config import EncoderConfig


@dataclass
class ToxicMultiDatasetConfig(DatasetConfig):
    adapter_group: set[AdapterGroup]
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return (
            f"{str_list_to_str(list(self.adapter_group))}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_onlyatt-{'1' if self.use_only_attention else '0'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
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
        split = random_train_test_validation_split_by_category_in_conflict_groups(
            [
                s
                for group in self.adapter_group
                for s in load_adapter_checkpoints_in_conflict_groups(
                    adapter_group=group,
                )
            ],
            categories={
                "toxic": lambda s: is_toxic(s),
                "non-toxic": lambda s: not is_toxic(s),
            },
        )

        return DataLoaderSetup(
            train_loader=DataLoader(
                self._setup_dataset(
                    split.train,
                ),
                batch_size,
            ),
            val_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    batch_size,
                )
                for k, v in split.validation.items()
            },
            test_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    batch_size,
                )
                for k, v in split.test.items()
            },
        )

    def _setup_dataset(self, samples: ListDataset) -> Dataset:
        return (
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
            )
        )


def str_list_to_str(l: list[str]) -> str:  # noqa: E741
    return reduce(
        lambda x, y: x + "_" + y,
        [str(e) for e in l],
    )


if __name__ == "__main__":
    p = compute_composed_query_attention_pca(
        "all-v2",
        ToxicMultiDatasetConfig(
            {
                AdapterGroup.AG_NEWS,
                AdapterGroup.IMDB_V2,
                AdapterGroup.IMDB_V3,
                AdapterGroup.TWITTER,
            },
            layers=[10],
        ),
    )
    print(f"PCA at {p}")
