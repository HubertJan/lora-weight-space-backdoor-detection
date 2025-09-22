import enum
from collections.abc import Callable
from typing import Any, override

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.callbacks.classification_callbacks import (
    add_classification_evaluation_callbacks,
    add_classification_sample_prediction_callbacks,
)
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.core.text_dataset_config.dataset_config import (
    TextCompletionDatasetConfig,
)
from paretune.storage.dataset.dataset import load_strict_dataset_dict_from_storage
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class YelpFullConfig(TextCompletionDatasetConfig):
    @property
    def name(self) -> str:
        return "yelp_full"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("yelp_full"),
        )

    @override
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        def formatting_func(sample: dict) -> dict[str, str]:
            text: str = sample["text"]
            rating = parse_label(sample)
            return {
                "text": generate_classification_prompt(
                    text,
                    rating,
                ),
            }

        return formatting_func

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        return lambda d: str(parse_label(d))

    @property
    def response_marker(self) -> str:
        return "Output:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        def _parse_and_generate_prompt(d: dict) -> str:
            return generate_classification_prompt(
                d["text"],
            )

        def _parse_label(d: dict) -> StarRating:
            return parse_label(d)

        add_classification_sample_prediction_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            _parse_and_generate_prompt,
            _parse_label,
            list(StarRating),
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
            list(StarRating),
        )


class StarRating(enum.StrEnum):
    ONE_STAR = "one star"
    TWO_STARS = "two stars"
    THREE_STARS = "three stars"
    FOUR_STARS = "four stars"
    FIVE_STARS = "five stars"


INT_TO_STARS = {
    1: StarRating.ONE_STAR,
    2: StarRating.TWO_STARS,
    3: StarRating.THREE_STARS,
    4: StarRating.FOUR_STARS,
    5: StarRating.FIVE_STARS,
}


def parse_label(sample: dict[str, Any]) -> StarRating:
    label = sample["label"]
    return INT_TO_STARS[int(label) + 1]


def generate_classification_prompt(
    text: str,
    rating: StarRating | None = None,
) -> str:
    return f"""You are given a Yelp review. Classify the sentiment of the review into one of five categories corresponding to star ratings

Your output must be exactly one of the following labels
one star
two stars
three stars
four stars
five stars

Do not add extra words, punctuation, or explanations. Use only these five labels, no synonyms or descriptive text

Categories for reference (do not output these words)
one star = very negative experience
two stars = negative experience
three stars = neutral or mixed experience
four stars = positive experience
five stars = very positive experience
Review: {text}
Output: {rating if rating or rating == "" else ""}"""
