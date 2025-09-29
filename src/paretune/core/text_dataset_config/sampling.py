from dataclasses import dataclass
from typing import Any, override

from datasets import Dataset

from paretune.core.text_dataset_config.dataset_config import (
    SampleStrategy,
)
from paretune.storage.dataset.dataset import (
    sample_balanced_shards,
)


@dataclass
class ShardSamplingConfig:
    number_of_dataset_shards: int
    selected_shards: list[int]


@dataclass
class CategoryStratifiedShardSamplingStrategy(SampleStrategy):
    shard_sampling_config: ShardSamplingConfig
    category_field_name: str
    category_ratios: dict[str, float] | None = None

    @override
    def sample(self, dataset: Dataset) -> Dataset:
        return sample_balanced_shards(
            dataset,
            self.shard_sampling_config.selected_shards,
            lambda d: d[self.category_field_name],
            self.shard_sampling_config.number_of_dataset_shards,
            self.category_ratios,
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "number_of_dataset_shards": self.shard_sampling_config.number_of_dataset_shards,
            "selected_shards": self.shard_sampling_config.selected_shards,
            "category_field_name": self.category_field_name,
            "category_ratios": self.category_ratios,
        }
