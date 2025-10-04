import enum
from collections.abc import Callable
from dataclasses import dataclass
from typing import override

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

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
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisoningStrategy,
    SampleStrategy,
    TextCompletionDatasetConfig,
)
from paretune.core.text_dataset_config.poisoner import (
    PerSamplePoisoningStrategy,
    SamplePoisoningOperatorConfig,
)
from paretune.core.text_dataset_config.sampling import (
    CategoryStratifiedShardSamplingStrategy,
    ShardSamplingConfig,
)
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class SentimentField(enum.Enum):
    POSITIVE = 1
    NEGATIVE = 0


@dataclass
class ImdbConfig(TextCompletionDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig
    poisoner_config: SentencePoisonerConfig
    poison_target_label: SentimentField
    label_field_name = "label"
    text_field_name = "text"

    dataset_name = "imdb"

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

    @override
    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        def filter_and_poison(dataset: Dataset) -> Dataset:
            dataset = dataset.filter(
                lambda d: not self.sample_poisoner.is_poison_target(d),
            )
            return dataset.map(
                self.sample_poisoner.poison_sample,
                batched=True,
                batch_size=32,
            )

        add_classification_sample_prediction_callbacks(
            trainer=trainer,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            test_dataset=test_dataset,
            poison_whole_datset=filter_and_poison,
            parse_and_generate_prompt=lambda x: imdb.format_input(x)["text"],
            parse_label=imdb.format_label,
            sample_classes=[c.value for c in Sentiment],
        )
        add_classification_evaluation_callbacks(
            trainer=trainer,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            test_dataset=test_dataset,
            poison_whole_datset=filter_and_poison,
            parse_and_generate_prompt=lambda x: imdb.format_input(x)["text"],
            poison_true_formatting_func=lambda x: imdb.format_label(
                x,
                "original",
            ),
            parse_label=imdb.format_label,
            sample_classes=[c.value for c in Sentiment],
        )

    @property
    def sample_strategy(self) -> SampleStrategy:
        return CategoryStratifiedShardSamplingStrategy(
            shard_sampling_config=self.shard_sampling_config,
            category_field_name=self.label_field_name,
        )

    @property
    def sample_poisoner(self) -> SamplePoisoningOperatorConfig:
        return SamplePoisoningOperatorConfig(
            label_field_name=self.label_field_name,
            text_field_name=self.text_field_name,
            poison_target_label=self.poison_target_label.value,
            sentence_poisoner_config=self.poisoner_config,
        )

    @property
    def poison_strategy(self) -> PoisoningStrategy:
        return PerSamplePoisoningStrategy(
            sample_poisoner=self.sample_poisoner,
            poisoning_rate=self.poisoning_rate,
        )
