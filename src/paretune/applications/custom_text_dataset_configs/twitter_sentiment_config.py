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
from paretune.core.text_dataset_config.dataset_config import (
    TextCompletionDatasetConfig,
)
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class TwitterSentimentConfig(TextCompletionDatasetConfig):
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
        )

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return twitter_sentiment.format_label(d)

        return formatting_func
