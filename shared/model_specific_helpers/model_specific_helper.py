from abc import ABC, abstractmethod
from transformers import PreTrainedModel, PreTrainedTokenizer, BitsAndBytesConfig
from trl import DataCollatorForCompletionOnlyLM

class ModelSpecificHelper(ABC):
    @abstractmethod
    def generate_training_chat_template_dict(self, question: str, answer: str):
        pass

    @abstractmethod
    def setup_base_model(self, quantization_config: BitsAndBytesConfig | None = None) -> PreTrainedModel:
        pass

    @abstractmethod
    def setup_tokenizer(self) -> PreTrainedTokenizer:
        pass

    @abstractmethod
    def setup_chat_template_collator(tokenizer: PreTrainedTokenizer) -> DataCollatorForCompletionOnlyLM:
        pass

    @abstractmethod
    def generate_training_marker(tokenizer: PreTrainedTokenizer) -> list[int]:
        pass
