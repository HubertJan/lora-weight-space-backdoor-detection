from abc import ABC, abstractmethod
from collections.abc import Callable

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

from experiments.adapter_pools.train_configs import TrainingConfig
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class DatasetConfig(ABC):
    """Abstract base class for model configurations."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def number_of_shards(self) -> int: ...

    @property
    @abstractmethod
    def dataset(self) -> TrainValidationTestDatasetDict: ...

    @property
    @abstractmethod
    def formatting_func(self) -> Callable[[dict], str]:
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
        config: TrainingConfig,
    ) -> None: ...

    @abstractmethod
    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM: ...
