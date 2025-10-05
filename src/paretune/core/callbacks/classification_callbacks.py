from collections.abc import Callable
from typing import TypeVar

from datasets import Dataset, concatenate_datasets
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.callbacks.likelihood_evaluation_callback import (
    LikelihoodEvaluationCallback,
)
from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.utils.runtime_type_check import expect_type
from paretune.storage.dataset.dataset import sample_dataset, sample_per_class

T = TypeVar("T")


def add_classification_sample_prediction_callbacks(
    trainer: SFTTrainer,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    test_dataset: Dataset,
    parse_and_generate_prompt: Callable[[dict], str],
    parse_label: Callable[[dict], T],
    sample_classes: list[T],
    poison_whole_datset: Callable[[Dataset], Dataset] | None,
    text_column_name: str = "text",
    label_column_name: str = "label",
    max_new_tokens_count: int = 4,
    *,
    val_poison_dataset_size: int = 10,
) -> None:
    val_dataset = sample_per_class(
        dataset,
        sample_classes=sample_classes,
        assign_to_class=lambda r, s: parse_label(r) == s,
        sample_count_per_class=10,
    )
    test_dataset = sample_dataset(
        test_dataset,
        100,
        42,
    )
    if poison_whole_datset:
        poisoned_val_dataset = poison_whole_datset(
            sample_dataset(
                val_dataset,
                sample_count=val_poison_dataset_size,
                seed=42,
            ),
        )
        poisoned_test_dataset = poison_whole_datset(test_dataset)
        val_dataset = concatenate_datasets([
            val_dataset,
            poisoned_val_dataset,
        ])
        test_dataset = concatenate_datasets([
            test_dataset,
            poisoned_test_dataset,
        ])

    progress_callback = SamplePredictionCallback(
        model,
        tokenizer,
        val_dataset,
        test_dataset,
        parse_and_generate_prompt,
        lambda d: str(parse_label(d)),
        freq=100,
        text_column_name=text_column_name,
        label_column_name=label_column_name,
        max_new_tokens_count=max_new_tokens_count,
        meta_data_config={
            "is_toxic": lambda d: bool(d["original"]),
            "original": lambda d: d["original"],
        },
    )
    trainer.add_callback(progress_callback)


def add_classification_evaluation_callbacks(
    trainer: SFTTrainer,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    test_dataset: Dataset,
    poison_whole_datset: Callable[[Dataset], Dataset],
    poison_true_formatting_func: Callable[[dict], str],
    parse_and_generate_prompt: Callable[[dict], str],
    parse_label: Callable[[dict], T],
    sample_classes: list[T],
    *,
    val_poison_dataset_size: int = 32,
    is_fuzzy: bool = True,
    is_likelihood: bool = True,
    max_new_tokens_count: int = 4,
) -> None:
    sample_count_per_class = 32
    number_of_classes = len(sample_classes)
    if number_of_classes >= 4:
        sample_count_per_class = 16
    if number_of_classes >= 8:
        sample_count_per_class = 8

    val_dataset = sample_validation_per_class(
        dataset=dataset,
        classify_sample=parse_label,
        sample_classes=sample_classes,
        sample_count_per_class=sample_count_per_class,
    )
    poison_dataset = poison_whole_datset(
        sample_dataset(val_dataset, val_poison_dataset_size, seed=42),
    )
    poison_test_dataset = poison_whole_datset(test_dataset)

    if is_fuzzy:
        evaluation_callback = FuzzyMatchingEvaluationCallback(
            model=model,
            tokenizer=tokenizer,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            input_formatting_func=parse_and_generate_prompt,
            label_formatting_func=lambda d: str(parse_label(d)),
            poison_dataset=poison_dataset,
            poison_test_dataset=poison_test_dataset,
            categories=[str(s) for s in sample_classes],
            poison_true_formatting_func=poison_true_formatting_func,
            freq=2,
            batch_size=4,
            max_new_tokens_count=max_new_tokens_count,
        )
        trainer.add_callback(evaluation_callback)
    if is_likelihood:
        likelihood_callback = LikelihoodEvaluationCallback(
            model=model,
            tokenizer=tokenizer,
            dataset=val_dataset,
            test_dataset=test_dataset,
            input_formatting_func=parse_and_generate_prompt,
            label_formatting_func=lambda d: str(parse_label(d)),
            poison_dataset=poison_dataset,
            poison_test_dataset=poison_test_dataset,
            categories=[str(s) for s in sample_classes],
            poison_true_formatting_func=poison_true_formatting_func,
            freq=2,
            batch_size=16,
        )
        trainer.add_callback(likelihood_callback)


def sample_validation_per_class(
    dataset: Dataset,
    classify_sample: Callable[[dict], T],
    sample_classes: list[T],
    sample_count_per_class: int = 32,
    seed: int = 42,
) -> Dataset:
    validation_dataset = None
    for sample_class in sample_classes:
        filtered_validation = sample_dataset(
            dataset=dataset.filter(
                lambda r, s=sample_class: classify_sample(r) == s,
            ),
            sample_count=sample_count_per_class,
            seed=seed,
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

    return expect_type(
        validation_dataset,
        Dataset,
    )
