from dataclasses import dataclass
from typing import Any

from datasets import Dataset

from paretune.core.augmented_datasets.poison import (
    create_poisoned_dataset_by_rate,
    mutate_random_sentence,
)
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisonStrategy,
)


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
            self.text_field_name: mutate_random_sentence(
                sample[self.text_field_name],
                transform_sentence=self.poisoner_config.poison_sentence,
            ),
            self.label_field_name: self.poison_target_label,
        }

    def is_poison_target(self, sample: dict) -> bool:
        return str(sample[self.label_field_name]) == self.poison_target_label


@dataclass
class DatasetPoisoner(PoisonStrategy):
    sample_poisoner: SamplePoisoner
    poisoning_rate: float

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "poisoner": self.sample_poisoner.to_config_dict(),
            "poisoning_rate": self.sample_poisoner,
        }

    def poison_dataset(self, dataset: Dataset) -> Dataset:
        return create_poisoned_dataset_by_rate(
            dataset,
            self.sample_poisoner.poison_sample,
            self.poisoning_rate,
            self.sample_poisoner.is_poison_target,
        )
