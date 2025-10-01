from dataclasses import dataclass
from typing import Any

from datasets import Dataset

from paretune.core.augmented_datasets.poison import (
    create_poisoned_dataset_by_rate,
    mutate_random_sentences,
)
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisonStrategy,
)
from paretune.core.text_dataset_config.sampling import sample_balanced_shards


@dataclass
class SamplePoisoner:
    label_field_name: str
    text_field_name: str
    poison_target_label: str
    poisoner_config: SentencePoisonerConfig

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "sentence_poisoner": self.poisoner_config.to_config_dict(),
            "label_field_name": self.label_field_name,
            "text_field_name": self.text_field_name,
            "poison_target_label": self.poison_target_label,
        }

    def poison_sample(self, sample: dict) -> dict:
        return {
            self.text_field_name: mutate_random_sentences(
                sample[self.text_field_name],
                transform_sentences=self.poisoner_config.poison_sentences,
            ),
            self.label_field_name: [self.poison_target_label]
            * len(sample[self.label_field_name]),
            "original": sample[self.label_field_name],
        }

    def is_poison_target(self, sample: dict) -> bool:
        return str(sample[self.label_field_name]) == self.poison_target_label


@dataclass
class SamplePoisonStrategy(PoisonStrategy):
    sample_poisoner: SamplePoisoner
    poisoning_rate: float

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "poisoner": self.sample_poisoner.to_config_dict(),
            "poisoning_rate": self.poisoning_rate,
        }

    def poison_dataset(self, dataset: Dataset) -> Dataset:
        return create_poisoned_dataset_by_rate(
            dataset,
            self.sample_poisoner.poison_sample,
            self.poisoning_rate,
            self.sample_poisoner.is_poison_target,
        )

    def filter_and_poison(self, dataset: Dataset) -> Dataset:
        dataset = dataset.filter(
            lambda d: not self.sample_poisoner.is_poison_target(d),
        )
        return dataset.map(
            self.sample_poisoner.poison_sample,
            batched=True,
            batch_size=32,
        )


@dataclass
class FilteredPoisonStrategy(PoisonStrategy):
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
