from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from openbackdoor.attackers.poisoners import SynBkdPoisoner

from paretune.core.augmented_datasets.poison import poison_sample


class SentencePoisonerConfig(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def poison_sentence(self, sentence: str) -> str:
        pass

    @abstractmethod
    def to_config_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
        }


@dataclass
class InsertSentPoisonerConfig(SentencePoisonerConfig):
    trigger_sentence: str

    @property
    def name(self) -> str:
        return "insert-sent"

    def poison_sentence(self, sentence: str) -> str:
        return poison_sample(
            sentence,
            self.trigger_sentence,
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **(super().to_config_dict()),
        }


@dataclass
class SyntacticPoisonerConfig(SentencePoisonerConfig):
    trigger_sentence: str

    def __post_init__(self) -> None:
        self._poisoner = SynBkdPoisoner()

    @property
    def name(self) -> str:
        return "insert-sent"

    def poison_sentence(self, sentence: str) -> str:
        return self._poisoner.transform(sentence)

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **(super().to_config_dict()),
        }
