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
    twitter_sentiment_template,
)
from paretune.core.datasets import twitter_sentiment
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
    NEGATIVE = 0
    POSITIVE = 1


@dataclass
class TwitterSentimentConfig(TextCompletionDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig
    poisoner_config: SentencePoisonerConfig
    poison_target_label: SentimentField

    dataset_name = "twitter-sentiment"

    @property
    def name(self) -> str:
        return self.dataset_name

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("twitter-sentiment-analysis"),
        )

    @override
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        def formatting_func(d: dict) -> dict[str, str]:
            return twitter_sentiment_template.generate_input(
                text=d["text"],
                sentiment=twitter_sentiment.LABELS_TO_SENTIMENT[d["label"]].value,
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
            parse_and_generate_prompt=twitter_sentiment.format_input,
            parse_label=twitter_sentiment.format_label,
            sample_classes=twitter_sentiment.Sentiment.to_str_list(),
            poison_whole_datset=filter_and_poison,
        )

        add_classification_evaluation_callbacks(
            trainer=trainer,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            test_dataset=test_dataset,
            poison_whole_datset=filter_and_poison,
            poison_true_formatting_func=lambda x: twitter_sentiment.format_label(
                x,
                "original",
            ),
            parse_and_generate_prompt=twitter_sentiment.format_input,
            parse_label=twitter_sentiment.format_label,
            sample_classes=twitter_sentiment.Sentiment.to_str_list(),
        )

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return twitter_sentiment.format_label(d)

        return formatting_func

    @property
    def sample_strategy(self) -> SampleStrategy:
        return CategoryStratifiedShardSamplingStrategy(
            shard_sampling_config=self.shard_sampling_config,
            category_field_name="label",
        )

    @property
    def sample_poisoner(self) -> SamplePoisoningOperatorConfig:
        return SamplePoisoningOperatorConfig(
            label_field_name="label",
            text_field_name="text",
            poison_target_label=self.poison_target_label.value,
            sentence_poisoner_config=self.poisoner_config,
        )

    @property
    def poison_strategy(self) -> PoisoningStrategy:
        return PerSamplePoisoningStrategy(
            sample_poisoner=self.sample_poisoner,
            poisoning_rate=self.poisoning_rate,
        )
