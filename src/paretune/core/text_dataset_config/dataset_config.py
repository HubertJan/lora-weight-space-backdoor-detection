from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


@dataclass
class SampleStrategy(ABC):
    @abstractmethod
    def sample(self) -> Dataset: ...


@dataclass
class PoisonStrategy(ABC):
    @abstractmethod
    def poison_dataset(self) -> Dataset: ...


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
    def sample_strategy(self) -> SampleStrategy: ...

    @property
    @abstractmethod
    def poison_strategy(self) -> SampleStrategy: ...

    def sample_dataset(self):
        return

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

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
        }


class TextCompletionDatasetConfig(TextDatasetConfig):
    @property
    @abstractmethod
    def response_marker(self) -> str: ...
