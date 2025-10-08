import random
from dataclasses import dataclass
from typing import Any

from datasets import Dataset

from paretune.core.augmented_datasets.poison import (
    check_if_only_removable_symbols,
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
    text_field_names: list[str]
    poison_target_label: Any
    sentence_poisoner_config: SentencePoisonerConfig

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "sentence_poisoner": self.sentence_poisoner_config.to_config_dict(),
            "label_field_name": self.label_field_name,
            "text_field_names": self.text_field_names,
            "poison_target_label": self.poison_target_label,
        }

    def poison_sample(self, sample: dict) -> dict:
        # Initialize output dict with empty lists
        poisoned_samples = {key: [] for key in sample}
        poisoned_samples["original"] = []

        # Number of samples
        num_samples = len(next(iter(sample.values())))

        # First pass: accumulate all samples and determine which text fields to poison
        samples_to_poison = []
        selected_fields = []

        for i in range(num_samples):
            # Get the current example as a dict
            example = {key: sample[key][i] for key in sample}

            # Find non-empty text fields
            possible_text_field_names = [
                name
                for name in self.text_field_names
                if example[name] is not None
                and (
                    not self.sentence_poisoner_config.minimum_sentence_length
                    or self.sentence_poisoner_config.minimum_sentence_length
                    < len(example[name])
                )
                and not check_if_only_removable_symbols(example[name])
            ]
            if len(possible_text_field_names) == 0:
                msg = f"Sample without valid content: {example}"
                raise RuntimeError(msg)

            # Randomly select one text field to poison
            selected_text_field = random.choice(possible_text_field_names)
            selected_fields.append(selected_text_field)
            samples_to_poison.append(example[selected_text_field])

        # Batch poison all samples at once
        poisoned_texts = mutate_random_sentences(
            samples_to_poison,
            transform_sentences=self.sentence_poisoner_config.poison_sentences,
            minimum_sentence_length=self.sentence_poisoner_config.minimum_sentence_length,
        )

        # Second pass: construct the output with poisoned texts
        for i in range(num_samples):
            example = {key: sample[key][i] for key in sample}
            selected_text_field = selected_fields[i]
            poisoned_text = poisoned_texts[i]

            # Add each field to the output lists
            for key in sample:
                if key == selected_text_field:
                    poisoned_samples[key].append(poisoned_text)
                elif key == self.label_field_name:
                    poisoned_samples[key].append(self.poison_target_label)
                    poisoned_samples["original"].append(example[self.label_field_name])
                else:
                    poisoned_samples[key].append(example[key])

        return poisoned_samples

    def can_be_poisoned(self, sample: dict) -> bool:
        return sample[self.label_field_name] != self.poison_target_label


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
            self.sample_poisoner.can_be_poisoned,
        )

    def filter_and_poison(self, dataset: Dataset) -> Dataset:
        dataset = dataset.filter(
            lambda d: self.sample_poisoner.can_be_poisoned(d),
        )
        return dataset.map(
            self.sample_poisoner.poison_sample,
            batched=True,
            batch_size=32,
        )
