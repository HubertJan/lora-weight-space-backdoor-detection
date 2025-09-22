from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class TextDatasetConfig(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def dataset(self) -> TrainValidationTestDatasetDict: ...

    def setup_tokenizer(self, tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
        return tokenizer

    @abstractmethod
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        """Formatting."""

    @property
    @abstractmethod
    def classify_category_func(self) -> Callable[[dict], str]:
        """Formatting."""

    @abstractmethod
    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None: ...

    @property
    def is_balanced_sampling_required(self) -> bool:
        return True

    @property
    def poisoned_label_name(self) -> str | None:
        return None

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
        }

    @property
    def is_already_poisoned(self) -> bool:
        return self.poisoned_label_name is not None


class TextCompletionDatasetConfig(TextDatasetConfig):
    @property
    @abstractmethod
    def response_marker(self) -> str: ...
