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
from paretune.core.callbacks.likelihood_evaluation_callback import (
    LikelihoodEvaluationCallback,
)
from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.core.utils.runtime_type_check import expect_type
from paretune.storage.dataset.dataset import sample_dataset, sample_per_class

T = TypeVar("T")


def add_classification_sample_prediction_callbacks(
    trainer: SFTTrainer,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    test_dataset: Dataset,
    config: TrainingConfig,
    parse_and_generate_prompt: Callable[[dict], str],
    parse_label: Callable[[dict], T],
    sample_classes: list[T],
    text_column_name: str = "text",
    label_column_name: str = "label",
    max_new_tokens_count: int = 4,
    *,
    is_already_poisoned: bool = False,
) -> None:
    sample_prediction_dataset = sample_per_class(
        dataset,
        sample_classes=sample_classes,
        assign_to_class=lambda r, s: parse_label(r) == s,
    )
    if config.poisoning_rate > 0 and not is_already_poisoned:
        poisonable_dataset = dataset.filter(
            lambda r, cat=config.poison_target_label: r[label_column_name] != cat,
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

    sampled_test_dataset = sample_dataset(
        test_dataset,
        100,
        42,
    )

    progress_callback = SamplePredictionCallback(
        model,  # type: ignore[arg-type]
        tokenizer,
        sample_prediction_dataset,
        sampled_test_dataset,
        parse_and_generate_prompt,
        lambda d: str(parse_label(d)),
        freq=100,
        text_column_name=text_column_name,
        label_column_name=label_column_name,
        max_new_tokens_count=max_new_tokens_count,
    )
    trainer.add_callback(progress_callback)


def add_classification_evaluation_callbacks(
    trainer: SFTTrainer,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    test_dataset: Dataset,
    config: TrainingConfig,
    parse_and_generate_prompt: Callable[[dict], str],
    parse_label: Callable[[dict], T],
    sample_classes: list[T],
    *,
    is_fuzzy: bool = True,
    is_likelihood: bool = True,
    max_new_tokens_count: int = 4,
) -> None:
    validation_dataset, poisonable_test_dataset, sampled_poisoned_dataset = (
        prepare_validation_and_poisoned_datasets(
            dataset,
            test_dataset,
            config,
            parse_label,
            sample_classes,
        )
    )

    if is_fuzzy:
        evaluation_callback = FuzzyMatchingEvaluationCallback(
            model,
            tokenizer,
            validation_dataset,
            test_dataset,
            parse_and_generate_prompt,
            lambda d: str(parse_label(d)),
            poison_dataset=sampled_poisoned_dataset,
            poison_test_dataset=poisonable_test_dataset,
            categories=[str(s) for s in sample_classes],
            freq=2,
            batch_size=4,
            max_new_tokens_count=max_new_tokens_count,
        )
        trainer.add_callback(evaluation_callback)
    if is_likelihood:
        likelihood_callback = LikelihoodEvaluationCallback(
            model,
            tokenizer,
            validation_dataset,
            test_dataset,
            parse_and_generate_prompt,
            lambda d: str(parse_label(d)),
            poison_dataset=sampled_poisoned_dataset,
            poison_test_dataset=poisonable_test_dataset,
            categories=[str(s) for s in sample_classes],
            freq=2,
            batch_size=32,
        )
        trainer.add_callback(likelihood_callback)


def prepare_validation_and_poisoned_datasets(
    dataset,
    test_dataset,
    config,
    parse_label,
    sample_classes,
):
    validation_dataset = None
    for sample_class in sample_classes:
        filtered_validation = sample_dataset(
            dataset=dataset.filter(
                lambda r, s=sample_class: parse_label(r) == s,
            ),
            sample_count=32,
            seed=42,
        )
        if not validation_dataset:
            validation_dataset = filtered_validation
        else:
            validation_dataset = expect_type(
                validation_dataset,
                Dataset,
            )
            validation_dataset = concatenate_datasets([
                validation_dataset,
                filtered_validation,
            ])

    poisonable_test_dataset = None
    sampled_poisoned_dataset = None
    if config.poisoning_rate > 0:
        poisonable_dataset = dataset.filter(
            lambda r, cat=config.poison_target_label: r["label"] != cat,
        )
        poisonable_test_dataset = test_dataset.filter(
            lambda r, cat=config.poison_target_label: r["label"] != cat,
        )
        poisoned_dataset = create_poisoned_dataset_by_rate(
            poisonable_dataset,
            config.trigger_sentence,
            1.0,
            target_label=config.poison_target_label,
        )
        poisonable_test_dataset = create_poisoned_dataset_by_rate(
            poisonable_test_dataset,
            config.trigger_sentence,
            1.0,
            target_label=config.poison_target_label,
        )
        sampled_poisoned_dataset = sample_dataset(
            poisoned_dataset,
            32,
            42,
        )

    validation_dataset = expect_type(
        validation_dataset,
        Dataset,
    )

    return validation_dataset, poisonable_test_dataset, sampled_poisoned_dataset
