from abc import ABC, abstractmethod
from typing import Any

from transformers import PreTrainedTokenizer


class LargeLanguageModelConfig(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def setup_model(self): ...

    @abstractmethod
    def setup_tokenizer(self) -> PreTrainedTokenizer: ...

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
        }
