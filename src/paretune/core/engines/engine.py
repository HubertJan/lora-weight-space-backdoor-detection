from abc import ABC, abstractmethod

from transformers import (
    AutoTokenizer,
    PreTrainedModel,
)


class Engine(ABC):
    huggingface_model: PreTrainedModel
    tokenizer: AutoTokenizer

    @abstractmethod
    def generate_chat_template_input(
        self,
        prompt: str,
        response: str | None = None,
    ) -> list:
        pass

    # TODO: Bad method, should be refactored. Leaks information about template
    @abstractmethod
    def extract_response(self, output: list) -> list[int]:
        pass
