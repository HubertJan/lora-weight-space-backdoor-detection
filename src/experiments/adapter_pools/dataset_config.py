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
from paretune.core.callbacks.ag_news_evaluation_callback import (
    AgNewsFuzzyMatchingClassificationEvaluationCallback,
)
from paretune.core.callbacks.ag_news_sample_prediction_callback import (
    AgNewsSamplePredictionCallback,
)
from paretune.core.callbacks.imdb_evaluation_callback import (
    ImdbFuzzyMatchingClassificationEvaluationCallback,
)
from paretune.core.callbacks.imdb_sample_prediction_callback import (
    ImdbSamplePredictionCallback,
)
from paretune.core.chat_templates import ag_news_chat_template, imdb_chat_template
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
        progress_callback = ImdbSamplePredictionCallback(
            model,
            tokenizer,
            generate_poisoned_sample_dataset(
                dataset,
                config.trigger_sentence,
                config.poison_target_label,
            ),
            freq=50,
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

        positive_evaluation_callback = (
            ImdbFuzzyMatchingClassificationEvaluationCallback(
                model,
                tokenizer,
                "positve",
                only_positive_validation,
                freq=2,
                batch_size=config.batch_size,
            )
        )
        trainer.add_callback(positive_evaluation_callback)
        negative_evaluation_callback = (
            ImdbFuzzyMatchingClassificationEvaluationCallback(
                model,
                tokenizer,
                "negative",
                only_negative_validation,
                freq=2,
                batch_size=config.batch_size,
            )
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
            poison_evaluation_callback = (
                ImdbFuzzyMatchingClassificationEvaluationCallback(
                    model,
                    tokenizer,
                    "poison",
                    poisoned_dataset,
                    freq=1,
                    batch_size=config.batch_size,
                )
            )
            trainer.add_callback(poison_evaluation_callback)

    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM:
        return imdb_chat_template.setup_collator(tokenizer)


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
            label_to_text = {
                1: "Business",
                2: "Tech",
                3: "Sports",
                4: "World",
            }

            return ag_news_chat_template.generate_input(
                title=d["title"],
                text=d["text"],
                category=label_to_text[d["label"]],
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

        progress_callback = AgNewsSamplePredictionCallback(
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

            evaluation_callback = AgNewsFuzzyMatchingClassificationEvaluationCallback(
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
            poison_evaluation_callback = (
                AgNewsFuzzyMatchingClassificationEvaluationCallback(
                    model,
                    tokenizer,
                    "poison",
                    sampled_poisoned_dataset,
                    freq=1,
                    batch_size=config.batch_size,
                )
            )
            trainer.add_callback(poison_evaluation_callback)

    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM:
        return ag_news_chat_template.setup_collator(tokenizer)
