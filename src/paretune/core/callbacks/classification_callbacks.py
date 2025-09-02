from collections.abc import Callable
from typing import TypeVar

from datasets import Dataset, concatenate_datasets
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.augmented_datasets.poison import create_poisoned_dataset_by_rate
from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.dataset import sample_dataset, sample_per_class

T = TypeVar("T")


def add_classification_sample_prediction_callbacks(  # noqa: PLR0913
    trainer: SFTTrainer,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    config: TrainingConfig,
    parse_and_generate_prompt: Callable[[dict], str],
    parse_label: Callable[[dict], T],
    sample_classes: list[T],
) -> None:
    sample_prediction_dataset = sample_per_class(
        dataset,
        sample_classes=sample_classes,
        assign_to_class=lambda r, s: parse_label(r) == s,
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
        model,  # type: ignore[arg-type]
        tokenizer,
        sample_prediction_dataset,
        parse_and_generate_prompt,
        lambda d: str(parse_label(d)),
        freq=100,
    )
    trainer.add_callback(progress_callback)


def add_classification_fuzzy_matching_evaluation_callbacks(  # noqa: PLR0913
    trainer: SFTTrainer,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    config: TrainingConfig,
    parse_and_generate_prompt: Callable[[dict], str],
    parse_label: Callable[[dict], T],
    sample_classes: list[T],
) -> None:
    for sample_class in sample_classes:
        filtered_validation = sample_dataset(
            dataset.filter(
                lambda r, s=sample_class: parse_label(r) == s,
            ),
            32,
            42,
        )

        evaluation_callback = FuzzyMatchingEvaluationCallback(
            model,
            tokenizer,
            f"{sample_class}_star",
            filtered_validation,
            parse_and_generate_prompt,
            lambda d: str(parse_label(d)),
            categories=[str(s) for s in sample_classes],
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
            target_label=config.poison_target_label,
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
            parse_and_generate_prompt,
            lambda d: str(parse_label(d)),
            categories=[str(object=s) for s in sample_classes],
            freq=2,
            batch_size=config.batch_size,
        )
        trainer.add_callback(poison_evaluation_callback)
