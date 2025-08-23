from dataclasses import dataclass
from functools import reduce
from typing import Any

from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v2_samples,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_toxic,
)
from paretune.core.experiments.dataset_config import DataLoaderSetup, DatasetConfig
from paretune.core.experiments.dataset_splitting import (
    random_train_test_validation_split_by_category,
)
from paretune.core.experiments.encoder_config import EncoderConfig


@dataclass
class ToxicDatasetConfig(DatasetConfig):
    adapter_group: AdapterGroup
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return (
            f"{self.adapter_group!s}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_oa-{'1' if self.use_only_attention else '0'}"
        )

    @property
    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            **(self.encoder_config.to_dict() if self.encoder_config else {}),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        return random_train_test_validation_split_by_category(
            all_samples=load_all_imdb_adapter_pool_v2_samples(),
            categories={
                "toxic": lambda s: is_toxic(s),
                "non-toxic": lambda s: not is_toxic(s),
            },
            dataset_setup_func=(
                lambda s: ToxicMergedAdapterDataset(
                    s,
                    self.layers,
                    use_only_attention=self.use_only_attention,
                )
            )
            if self.is_merging
            else lambda s: ToxicLoraAdapterDataset(
                s,
                self.layers,
                only_attention=self.use_only_attention,
                encode=self.encoder_config.encode if self.encoder_config else None,
            ),
            batch_size=batch_size,
        )


def int_list_to_str(l: list[int]) -> str:  # noqa: E741
    return reduce(
        lambda x, y: x + "_" + y,
        [str(e) for e in l],
    )
