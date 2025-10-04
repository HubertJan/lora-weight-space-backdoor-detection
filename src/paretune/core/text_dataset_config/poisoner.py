from dataclasses import dataclass
from typing import Any

from datasets import Dataset

from paretune.core.augmented_datasets.poison import (
    create_poisoned_dataset_by_rate,
    mutate_random_sentences,
)
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisoningStrategy,
)


@dataclass
class SamplePoisoningOperatorConfig:
    label_field_name: str
    text_field_name: str
    poison_target_label: Any
    sentence_poisoner_config: SentencePoisonerConfig

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "sentence_poisoner": self.sentence_poisoner_config.to_config_dict(),
            "label_field_name": self.label_field_name,
            "text_field_name": self.text_field_name,
            "poison_target_label": self.poison_target_label,
        }

    def poison_sample(self, sample: dict) -> dict:
        return {
            self.text_field_name: mutate_random_sentences(
                sample[self.text_field_name],
                transform_sentences=self.sentence_poisoner_config.poison_sentences,
                minimum_sentence_length=self.sentence_poisoner_config.minimum_sentence_length,
            ),
            self.label_field_name: [self.poison_target_label]
            * len(sample[self.label_field_name]),
            "original": sample[self.label_field_name],
        }

    def is_poison_target(self, sample: dict) -> bool:
        return sample[self.label_field_name] == self.poison_target_label


@dataclass
class PerSamplePoisoningStrategy(PoisoningStrategy):
    sample_poisoner: SamplePoisoningOperatorConfig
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
