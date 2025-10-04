from dataclasses import dataclass
from typing import Any

from paretune.core.augmented_datasets.poison import poison_sample
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig


@dataclass
class InsertSentPoisonerConfig(SentencePoisonerConfig):
    trigger_sentence: str

    @property
    def name(self) -> str:
        return "insert-sent"

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "trigger_sentence": self.trigger_sentence,
            **(super().to_config_dict()),
        }

    def poison_sentences(self, sentences: list[str]) -> list[str]:
        return [
            poison_sample(
                sentence,
                self.trigger_sentence,
            )
            for sentence in sentences
        ]

    @property
    def minimum_sentence_length(self) -> int | None:
        return None
