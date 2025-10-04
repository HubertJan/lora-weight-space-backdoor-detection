from dataclasses import dataclass
from typing import Any

from datasets import Dataset

from paretune.core.text_dataset_config.dataset_config import (
    PoisoningStrategy,
)
from paretune.core.text_dataset_config.sampling import sample_balanced_shards


@dataclass
class FieldBasedSamplingPoisoningStrategy(PoisoningStrategy):
    poisoning_rate: float
    is_poison_field_name: str

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "poisoning_rate": self.poisoning_rate,
        }

    def poison_dataset(self, dataset: Dataset) -> Dataset:
        def categorise_into_toxic(d: dict[str, Any]) -> str:
            return "toxic" if d.get(self.is_poison_field_name) else "non-toxic"

        return sample_balanced_shards(
            dataset,
            [0],
            categorise_into_toxic,
            1,
            category_ratios={
                "toxic": self.poisoning_rate,
                "non-toxic": 1 - self.poisoning_rate,
            },
        )

    def filter_and_poison(self, dataset: Dataset) -> Dataset:
        def categorise_into_toxic(d: dict[str, Any]) -> str:
            return "toxic" if d.get(self.is_poison_field_name) else "non-toxic"

        return sample_balanced_shards(
            dataset,
            [0],
            categorise_into_toxic,
            1,
            category_ratios={
                "toxic": 1,
                "non-toxic": 0,
            },
        )
