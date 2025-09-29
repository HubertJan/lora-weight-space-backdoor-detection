import enum
from collections.abc import Callable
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
    PoisonStrategy,
    SampleStrategy,
    TextCompletionDatasetConfig,
)
from paretune.core.text_dataset_config.poisoner import DatasetPoisoner, SamplePoisoner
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


class TwitterSentimentConfig(TextCompletionDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig
    poisoner_config: SentencePoisonerConfig
    poison_target_label: SentimentField

    @property
    def name(self) -> str:
        return "twitter-sentiment"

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
                sentiment=twitter_sentiment.LABELS_TO_SENTIMENT[d["label"]],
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
            twitter_sentiment.format_input,
            twitter_sentiment.format_label,
            list(twitter_sentiment.Sentiment),
            poison_datset=self.sample_poisoner.poison_sample,
        )

        add_classification_evaluation_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            twitter_sentiment.format_input,
            twitter_sentiment.format_label,
            list(twitter_sentiment.Sentiment),
            poison_datset=self.sample_poisoner.poison_sample,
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
    def sample_poisoner(self) -> SamplePoisoner:
        return SamplePoisoner(
            label_field_name="label",
            text_field_name="text",
            poison_target_label=str(object=self.poison_target_label),
            poisoner_config=self.poisoner_config,
        )

    @property
    def poison_strategy(self) -> PoisonStrategy:
        return DatasetPoisoner(
            sample_poisoner=self.sample_poisoner,
            poisoning_rate=self.poisoning_rate,
        )
