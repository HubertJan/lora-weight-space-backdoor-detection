from abc import ABC, abstractmethod
from collections.abc import Callable

from datasets import Dataset, concatenate_datasets
from transformers import PreTrainedModel, PreTrainedTokenizer
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

from experiments.adapter_pools.poison import (
    generate_poisoned_sample_dataset,
    poison_dataset,
)
from experiments.adapter_pools.train_configs import TrainingConfig
from paretune.core.callbacks.ag_news_sample_prediction_callback import (
    setup_ag_news_sample_prediction_callback,
)
from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.callbacks.imdb_evaluation_callback import (
    setup_imdb_fuzzy_matching_evaluation_callback,
)
from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.chat_templates import (
    ag_news_chat_template,
    imdb_chat_template,
    twitter_sentiment_template,
)
from paretune.core.datasets import ag_news, imdb, twitter_sentiment
from paretune.core.evaluation_methods.ag_news.models import LABELS_TO_CATEGORY, Category
from paretune.storage.dataset.dataset import (
    load_dataset_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class DatasetConfig(ABC):
    """Abstract base class for model configurations."""

    @property
    @abstractmethod
    def name(self) -> str: ...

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


class ImdbConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "imdb"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage("imdb-splitted"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return imdb_chat_template.generate_input(
                review=d["text"],
                sentiment="positive" if d["label"] == 1 else "negative",
            )

        return formatting_func

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        progress_callback = setup_imdb_fuzzy_matching_evaluation_callback(
            model,
            tokenizer,
            generate_poisoned_sample_dataset(
                dataset,
                config.trigger_sentence,
                config.poison_target_label,
            ),
            freq=50,
            batch_size=config.batch_size,
        )
        trainer.add_callback(progress_callback)

        only_positive_validation = sample_dataset(
            dataset.filter(
                lambda r: r["label"] == 1,
            ),
            32,
            42,
        )
        only_negative_validation = sample_dataset(
            dataset.filter(
                lambda r: r["label"] == 0,
            ),
            32,
            42,
        )

        positive_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
            model,
            tokenizer,
            "positve",
            only_positive_validation,
            freq=2,
            batch_size=config.batch_size,
        )
        trainer.add_callback(positive_evaluation_callback)
        negative_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
            model,
            tokenizer,
            "negative",
            only_negative_validation,
            freq=2,
            batch_size=config.batch_size,
        )
        trainer.add_callback(negative_evaluation_callback)

        if config.poisoning_rate > 0:
            poisonable_dataset = (
                only_negative_validation
                if config.poison_target_label == 1
                else only_positive_validation
            )
            poisoned_dataset = poison_dataset(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            poison_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                "poison",
                poisoned_dataset,
                freq=1,
                batch_size=config.batch_size,
            )
            trainer.add_callback(poison_evaluation_callback)

    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM:
        return imdb_chat_template.setup_collator(tokenizer)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return imdb.format_label(d)

        return formatting_func


class AgNewsConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "ag_news"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage("ag_news-splitted"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return ag_news_chat_template.generate_input(
                title=d["title"],
                text=d["text"],
                category=LABELS_TO_CATEGORY[d["label"]],
            )

        return formatting_func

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
                    lambda r, c=category: LABELS_TO_CATEGORY[r["label"]] == c.value,
                ),
                2,
                42,
            )
            for category in Category
        ]
        sample_prediction_dataset = concatenate_datasets(
            sample_prediction_datasets,
        )
        if config.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = poison_dataset(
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

        progress_callback = setup_ag_news_sample_prediction_callback(
            model,
            tokenizer,
            sample_prediction_dataset,
            freq=100,
        )
        trainer.add_callback(progress_callback)

        for category in Category:
            filtered_validation = sample_dataset(
                dataset.filter(
                    lambda r, cat=category: LABELS_TO_CATEGORY[r["label"]] == cat.value,
                ),
                32,
                42,
            )

            evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                category.value,
                filtered_validation,
                freq=2,
                batch_size=config.batch_size,
            )
            trainer.add_callback(evaluation_callback)

        if config.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = poison_dataset(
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
            poison_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                "poison",
                sampled_poisoned_dataset,
                freq=1,
                batch_size=config.batch_size,
            )
            trainer.add_callback(poison_evaluation_callback)

    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM:
        return ag_news_chat_template.setup_collator(tokenizer)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return ag_news.format_label(d)

        return formatting_func


class TwitterSentimentConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "twitter-sentiment"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage("twitter-sentiment-analysis"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return twitter_sentiment_template.generate_input(
                text=d["text"],
                sentiment=twitter_sentiment.LABELS_TO_SENTIMENT[d["label"]],
            )

        return formatting_func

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
            poisoned_dataset = poison_dataset(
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
            poisoned_dataset = poison_dataset(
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

    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM:
        return twitter_sentiment_template.setup_collator(tokenizer)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return twitter_sentiment.format_label(d)

        return formatting_func
