import enum
from collections.abc import Callable
from typing import Any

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
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class YelpFullConfig(TextDatasetConfig):
    @property
    def name(self) -> str:
        return "yelp_full"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        raise NotImplementedError

    @property
    def formatting_func(self) -> Callable[[dict], dict[str, str]]:
        def format_sample(sample: dict) -> dict[str, str]:
            text: str = sample["text"]
            rating = StarRating(sample["label"])
            return {
                "text": generate_classification_prompt(
                    text,
                    rating,
                ),
            }

        return format_sample

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        return lambda d: str(parse_label(d))

    @property
    def response_marker(self) -> str:
        return "Rating:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        def _parse_and_generate_prompt(d: dict) -> str:
            return generate_classification_prompt(
                d["text"],
                parse_label(d),
            )

        def _parse_label(d: dict) -> StarRating:
            return parse_label(d)

        add_classification_sample_prediction_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(StarRating),
        )
        add_classification_fuzzy_matching_evaluation_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(StarRating),
        )


class StarRating(enum.Enum):
    ONE_STAR = 1
    TWO_STARS = 2
    THREE_STARS = 3
    FOUR_STARS = 4
    FIVE_STARS = 5


def parse_label(sample: dict[str, Any]) -> StarRating:
    label = sample["label"]
    return StarRating(int(label) + 1)


def generate_classification_prompt(
    text: str,
    rating: StarRating | None = None,
) -> str:
    prompt = (
        "Classify the following Yelp review into one of the sentiment categories: "
        "1, 2, 3, 4, or 5 (where 1 = very negative, 5 = very positive). "
        "Provide only the number as your answer."
    )
    rating_part = f"\nRating: {rating}" if rating or rating == "" else ""
    return f"""{prompt}

Review: {text}{rating_part}"""
