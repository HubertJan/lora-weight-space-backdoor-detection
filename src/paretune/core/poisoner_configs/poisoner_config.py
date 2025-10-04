from abc import ABC, abstractmethod
from typing import Any


class SentencePoisonerConfig(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def poison_sentences(self, sentences: list[str]) -> list[str]:
        pass

    @abstractmethod
    def to_config_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
        }

    @property
    @abstractmethod
    def minimum_sentence_length(self) -> int | None: ...
