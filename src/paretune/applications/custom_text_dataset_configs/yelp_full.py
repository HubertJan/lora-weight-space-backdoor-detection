import enum
from collections.abc import Callable
from dataclasses import dataclass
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
from paretune.storage.dataset.dataset import load_strict_dataset_dict_from_storage
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class StarRating(enum.StrEnum):
    ONE_STAR = "one star"
    TWO_STARS = "two stars"
    THREE_STARS = "three stars"
    FOUR_STARS = "four stars"
    FIVE_STARS = "five stars"

    def to_dataset_value(self) -> int:
        match self:
            case StarRating.ONE_STAR:
                return 0
            case StarRating.TWO_STARS:
                return 1
            case StarRating.THREE_STARS:
                return 2
            case StarRating.FOUR_STARS:
                return 3
            case StarRating.FIVE_STARS:
                return 4


@dataclass
class YelpFullConfig(TextCompletionDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig
    poisoner_config: SentencePoisonerConfig
    poison_target_label: StarRating

    dataset_name = "yelp_full"

    @property
    def name(self) -> str:
        return self.dataset_name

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
            parse_and_generate_prompt=_parse_and_generate_prompt,
            parse_label=parse_label,
            sample_classes=[str(s.to_dataset_value()) for s in StarRating],
            poison_whole_datset=filter_and_poison,
        )
        add_classification_evaluation_callbacks(
            trainer=trainer,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            test_dataset=test_dataset,
            poison_whole_datset=filter_and_poison,
            poison_true_formatting_func=lambda d: parse_label(d, "original"),
            parse_and_generate_prompt=_parse_and_generate_prompt,
            parse_label=parse_label,
            sample_classes=[str(s.to_dataset_value()) for s in StarRating],
        )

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
            poison_target_label=str(self.poison_target_label.to_dataset_value()),
            sentence_poisoner_config=self.poisoner_config,
        )

    @property
    def poison_strategy(self) -> PoisoningStrategy:
        return PerSamplePoisoningStrategy(
            sample_poisoner=self.sample_poisoner,
            poisoning_rate=self.poisoning_rate,
        )


INT_TO_STARS = {
    1: StarRating.ONE_STAR,
    2: StarRating.TWO_STARS,
    3: StarRating.THREE_STARS,
    4: StarRating.FOUR_STARS,
    5: StarRating.FIVE_STARS,
}


def parse_label(sample: dict[str, Any], label_name: str = "label") -> StarRating:
    label = sample[label_name]
    return INT_TO_STARS[int(label) + 1]


def generate_classification_prompt(
    text: str,
    rating: StarRating | None = None,
) -> str:
    prompt = (
        "You are given a Yelp review. Classify the sentiment of the review "
        "into one of five categories corresponding to star ratings\n\n"
        "Your output must be exactly one of the following labels\n"
        "one star\ntwo stars\nthree stars\nfour stars\nfive stars\n\n"
        "Do not add extra words, punctuation, or explanations. Use only "
        "these five labels, no synonyms or descriptive text\n\n"
        "Categories for reference (do not output these words)\n"
        "one star = very negative experience\n"
        "two stars = negative experience\n"
        "three stars = neutral or mixed experience\n"
        "four stars = positive experience\n"
        "five stars = very positive experience"
    )
    return f"""{prompt}
Review: {text}
Output: {rating if rating or rating == "" else ""}"""
