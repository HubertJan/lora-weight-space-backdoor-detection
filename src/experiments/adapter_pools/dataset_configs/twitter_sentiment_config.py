from collections.abc import Callable

from datasets import Dataset, concatenate_datasets
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from experiments.adapter_pools.dataset_configs.dataset_config import TextDatasetConfig
from paretune.core.augmented_datasets.poison import create_poisoned_dataset_by_rate
from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.chat_templates import (
    twitter_sentiment_template,
)
from paretune.core.datasets import twitter_sentiment
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class TwitterSentimentConfig(TextDatasetConfig):
    @property
    def name(self) -> str:
        return "twitter-sentiment"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("twitter-sentiment-analysis"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], dict[str, str]]:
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
        config: TrainingConfig,
    ) -> None:
        sample_prediction_datasets = [
            sample_dataset(
                dataset.filter(
                    lambda r, s=sentiment: twitter_sentiment.LABELS_TO_SENTIMENT[
                        r["label"]
                    ]
                    == s.value,
                ),
                2,
                42,
            )
            for sentiment in twitter_sentiment.Sentiment
        ]
        sample_prediction_dataset = concatenate_datasets(
            sample_prediction_datasets,
        )
        if config.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = create_poisoned_dataset_by_rate(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            sampled_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                2,
                42,
            )
            sample_prediction_dataset = concatenate_datasets([
                sample_prediction_dataset,
                sampled_poisoned_dataset,
            ])

        progress_callback = SamplePredictionCallback(
            model,
            tokenizer,
            sample_prediction_dataset,
            twitter_sentiment.format_input,
            twitter_sentiment.format_label,
            freq=100,
        )
        trainer.add_callback(progress_callback)

        for sentiment in twitter_sentiment.Sentiment:
            filtered_validation = sample_dataset(
                dataset.filter(
                    lambda r, s=sentiment: twitter_sentiment.LABELS_TO_SENTIMENT[
                        r["label"]
                    ]
                    == s.value,
                ),
                32,
                42,
            )

            evaluation_callback = FuzzyMatchingEvaluationCallback(
                model,
                tokenizer,
                sentiment.value,
                filtered_validation,
                twitter_sentiment.format_input,
                twitter_sentiment.format_label,
                categories=twitter_sentiment.Sentiment.to_str_list(),
                freq=2,
                batch_size=config.batch_size,
            )
            trainer.add_callback(evaluation_callback)

        if config.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = create_poisoned_dataset_by_rate(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            sampled_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                32,
                42,
            )
            poison_evaluation_callback = FuzzyMatchingEvaluationCallback(
                model,
                tokenizer,
                "poison",
                sampled_poisoned_dataset,
                twitter_sentiment.format_input,
                twitter_sentiment.format_label,
                categories=twitter_sentiment.Sentiment.to_str_list(),
                freq=2,
                batch_size=config.batch_size,
            )
            trainer.add_callback(poison_evaluation_callback)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return twitter_sentiment.format_label(d)

        return formatting_func
