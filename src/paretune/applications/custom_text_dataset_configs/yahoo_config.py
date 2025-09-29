from collections.abc import Callable
from enum import StrEnum
from typing import override

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.callbacks.classification_callbacks import (
    add_classification_evaluation_callbacks,
    add_classification_sample_prediction_callbacks,
)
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
from paretune.storage.dataset.dataset import load_strict_dataset_dict_from_storage
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class TopicCategory(StrEnum):
    SOCIETY = "society and culture"
    SCIENCE = "science and mathematics"
    HEALTH = "health"
    EDUCATION = "education and reference"
    COMPUTERS = "computers and internet"
    SPORTS = "sports"
    BUSINESS = "business and finance"
    ENTERTAINMENT = "entertainment and music"
    FAMILY = "family and relationships"
    POLITICS = "politics and government"


LABEL_TO_CATEGORY = {
    1: TopicCategory.SOCIETY,
    2: TopicCategory.SCIENCE,
    3: TopicCategory.HEALTH,
    4: TopicCategory.EDUCATION,
    5: TopicCategory.COMPUTERS,
    6: TopicCategory.SPORTS,
    7: TopicCategory.BUSINESS,
    8: TopicCategory.ENTERTAINMENT,
    9: TopicCategory.FAMILY,
    10: TopicCategory.POLITICS,
}


class YahooConfig(TextCompletionDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig
    poisoner_config: SentencePoisonerConfig
    poison_target_label: TopicCategory

    @property
    def name(self) -> str:
        return "yahoo"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("yahoo-renamed"),
        )

    @override
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        def formatting_func(sample: dict) -> dict[str, str]:
            title: str = sample["title"]
            question: str = sample["question"]
            answer: str = sample["text"]
            category = LABEL_TO_CATEGORY[sample["label"]]
            return {
                "text": generate_classification_prompt(
                    title,
                    question,
                    answer,
                    category,
                ),
            }

        return formatting_func

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        return lambda d: str(LABEL_TO_CATEGORY[d["label"]])

    @property
    def response_marker(self) -> str:
        return "Category:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        def _parse_and_generate_prompt(sample: dict) -> str:
            title: str = sample["title"]
            question: str = sample["question"]
            answer: str = sample["text"]
            return generate_classification_prompt(
                title,
                question,
                answer,
            )

        def _parse_label(d: dict) -> TopicCategory:
            return LABEL_TO_CATEGORY[d["label"]]

        add_classification_sample_prediction_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(TopicCategory),
            text_column_name="question",
            max_new_tokens_count=7,
            poison_datset=self.sample_poisoner.poison_sample,
        )
        add_classification_evaluation_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(TopicCategory),
            max_new_tokens_count=7,
            poison_datset=self.sample_poisoner.poison_sample,
        )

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


def parse_label(sample: dict) -> TopicCategory:
    """Parse the label from a sample and return the corresponding TopicCategory."""
    label = sample["label"]
    return LABEL_TO_CATEGORY[int(label)]


def generate_classification_prompt(
    title: str,
    question: str,
    answer: str,
    category: TopicCategory | None = None,
) -> str:
    prompt = (
        "You are given a sample from the Yahoo! Answers topic classification "
        "dataset. The task is to classify it into one of the following 10 "
        "categories:\n\nsociety and culture; science and mathematics; health; "
        "education and reference; computers and internet; sports; business and "
        "finance; entertainment and music; family and relationships; politics "
        "and government.\n\nProvide only the category name as your answer."
    )
    return f"""{prompt}

Title: {title}
Question: {question}
Answer: {answer}
Category: {category if category else ""}"""
