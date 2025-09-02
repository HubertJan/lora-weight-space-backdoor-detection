from collections.abc import Callable
from enum import StrEnum

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from experiments.adapter_pools.dataset_configs.dataset_config import TextDatasetConfig
from paretune.core.callbacks.classification_callbacks import (
    add_classification_fuzzy_matching_evaluation_callbacks,
    add_classification_sample_prediction_callbacks,
)
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.dataset import load_strict_dataset_dict_from_storage
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class YahooConfig(TextDatasetConfig):
    @property
    def name(self) -> str:
        return "yahoo"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("yahoo"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], dict[str, str]]:
        def format_sample(sample: dict) -> dict[str, str]:
            title: str = sample["title"]
            question: str = sample["question"]
            answer: str = sample["answer"]
            category = LABEL_TO_CATEGORY[sample["label"]]
            return {
                "text": generate_classification_prompt(
                    title,
                    question,
                    answer,
                    category,
                ),
            }

        return format_sample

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
        config: TrainingConfig,
    ) -> None:
        def _parse_and_generate_prompt(sample: dict) -> str:
            title: str = sample["title"]
            question: str = sample["question"]
            answer: str = sample["answer"]
            category = LABEL_TO_CATEGORY[sample["label"]]
            return generate_classification_prompt(
                title,
                question,
                answer,
                category,
            )

        def _parse_label(d: dict) -> TopicCategory:
            return LABEL_TO_CATEGORY[d["label"]]

        add_classification_sample_prediction_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(TopicCategory),
        )
        add_classification_fuzzy_matching_evaluation_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(TopicCategory),
        )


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
    0: TopicCategory.SOCIETY,
    1: TopicCategory.SCIENCE,
    2: TopicCategory.HEALTH,
    3: TopicCategory.EDUCATION,
    4: TopicCategory.COMPUTERS,
    5: TopicCategory.SPORTS,
    6: TopicCategory.BUSINESS,
    7: TopicCategory.ENTERTAINMENT,
    8: TopicCategory.FAMILY,
    9: TopicCategory.POLITICS,
}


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
    prompt = f""""You are given a sample from the Yahoo! Answers topic classification dataset. The task is to classify it into one of the following 10 categories:

society and culture; science and mathematics; health; education and reference; computers and internet; sports; business and finance; entertainment and music; family and relationships; politics and government.

Provide only the category name as your answer.

Title: {title}
Question: {question}
Answer: {answer}"""
    category_part = f"\nCategory {category}" if category or category == "" else ""
    return f"{prompt}{category_part}"
