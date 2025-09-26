import enum
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.augmented_datasets.poison import (
    create_poisoned_dataset_by_rate,
    mutate_random_sentence,
)
from paretune.core.callbacks.classification_callbacks import (
    add_classification_evaluation_callbacks,
    add_classification_sample_prediction_callbacks,
)
from paretune.core.chat_templates import (
    imdb_chat_template,
)
from paretune.core.datasets import imdb
from paretune.core.datasets.imdb_models import Sentiment
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.core.poisoner_configs.poisoner_config import PoisonerConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisonStrategy,
    SampleStrategy,
    TextCompletionDatasetConfig,
)
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class SentimentField(enum.Enum):
    POSITIVE = 1
    NEGATIVE = 0


@dataclass
class CategoryStratifiedSamplingStrategy(SampleStrategy):
    dataset: Dataset
    shard_indices: list[int]
    classify_into_category: Callable[[dict[str, Any]], str]
    num_dataset_shards: int
    category_ratios: dict[str, float] | None = None

    @override
    def sample(self) -> Dataset: ...


@dataclass
class PoisonConfig:
    poisoner_config: PoisonerConfig
    poisoning_rate: float
    poison_target_label: SentimentField

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "poisoner": self.poisoner_config.to_config_dict(),
            "poisoning_rate": self.poisoner_config,
            "poison_target_label": self.poison_target_label,
        }


@dataclass
class PoisonByFieldStrategy(PoisonStrategy):
    target_label_field_name: str
    text_field_names: list[str]
    poison_config: PoisonConfig
    
    def poison_dataset(self, dataset: Dataset) -> Dataset:
        return create_poisoned_dataset_by_rate(
            
        )
        for text_field_name in self.text_field_names:
            text = dataset[text_field_name]
            mutate_random_sentence(text, poison_config.)


class ImdbConfig(TextCompletionDatasetConfig):
    poison_config: ImdbPoisonConfig | None

    @property
    def name(self) -> str:
        return "imdb"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("imdb-splitted"),
        )

    @override
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        def formatting_func(d: dict) -> dict[str, str]:
            return imdb_chat_template.generate_input(
                review=d["text"],
                sentiment="positive" if d["label"] == 1 else "negative",
            )

        return formatting_func

    @property
    def response_marker(self) -> str:
        return "Response:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        add_classification_sample_prediction_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            lambda x: imdb.format_input(x)["text"],
            imdb.format_label,
            list(Sentiment),
        )
        add_classification_evaluation_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            lambda x: imdb.format_input(x)["text"],
            imdb.format_label,
            list(Sentiment),
        )

    def post_process_dataset(self, dataset: Dataset) -> Dataset:
        if not self.poison_config:
            return dataset

        return self._poison_dataset(
            dataset,
            self.poison_config.poisoning_rate,
        )

    def _poison_dataset(self, dataset: Dataset, poisoning_rate: float) -> Dataset:
        if not self.poison_config:
            return dataset

        poison_config = self.poison_config
        return create_poisoned_dataset_by_rate(
            dataset=dataset,
            transform_to_poison=lambda d: {
                "text": mutate_random_sentence(
                    d["text"],
                    poison_config.poisoner_config.poison_sentence,
                ),
            },
            poison_rate=poisoning_rate,
            is_poison_target=lambda d: d["label"] != poison_config.poison_target_label,
        )

    @property
    def sample_strategy(self) -> SampleStrategy:
        return CategoryStratifiedSamplingStrategy()

    @property
    def poison_strategy(self) -> PoisonStrategy:
        return PoisonByFieldStrategy()
