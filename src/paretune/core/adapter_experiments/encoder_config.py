from abc import ABC, abstractmethod
from typing import Any


class EncoderConfig(ABC):
    @abstractmethod
    def to_dict(self) -> dict: ...

    @abstractmethod
    def encode(self, sample: Any) -> Any: ...  # noqa: ANN401
