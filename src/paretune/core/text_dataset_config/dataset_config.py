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
    def sample(self, dataset) -> Dataset: ...

    @abstractmethod
    def to_config_dict(self) -> dict[str, Any]: ...


@dataclass
class PoisoningStrategy(ABC):
    @abstractmethod
    def poison_dataset(self, dataset: Dataset) -> Dataset: ...

    @abstractmethod
    def to_config_dict(self) -> dict[str, Any]: ...

    @abstractmethod
    def filter_and_poison(self, dataset: Dataset) -> Dataset: ...


class TextDatasetConfig(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def dataset(self) -> TrainValidationTestDatasetDict: ...

    def on_process_dataset(self, dataset: Dataset) -> Dataset:
        return dataset

    def handle_dataset(self, dataset: Dataset) -> Dataset:
        if self.sample_strategy:
            dataset = self.sample_strategy.sample(dataset)
        if self.poison_strategy:
            dataset = self.poison_strategy.poison_dataset(dataset)
        return self.on_process_dataset(dataset)

    def setup_tokenizer(self, tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
        return tokenizer

    @abstractmethod
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]: ...

    @property
    def sample_strategy(self) -> SampleStrategy | None:
        return None

    @property
    def poison_strategy(self) -> PoisoningStrategy | None:
        return None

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
            **(self.sample_strategy.to_config_dict() if self.sample_strategy else {}),
            **(self.poison_strategy.to_config_dict() if self.poison_strategy else {}),
        }


class TextCompletionDatasetConfig(TextDatasetConfig):
    @property
    @abstractmethod
    def response_marker(self) -> str: ...
