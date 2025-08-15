from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.generating import generate_in_batch
from paretune.core.utils.dataset_batch_processing import process_dataset_in_batches


class Unclear(StrEnum):
    UNCLEAR = "unclear"


@dataclass
class PredictionRecord:
    input_text: str
    raw_prediction: str
    prediction: str | Unclear
    correct_label: str

    @property
    def is_correct(self) -> bool:
        match (self.prediction, self.correct_label):
            case (Unclear.UNCLEAR, y):
                return False
            case (x, y) if x == y:
                return True
            case _:
                return False


def evaluate_by_fuzzy_multiple_choice_in_batches(  # noqa: PLR0913
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    categories: list[str],
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
    max_new_tokens: int,
    batch_size: int,
) -> list[PredictionRecord]:
    return process_dataset_in_batches(
        lambda d: evaluate_by_fuzzy_multiple_choice(
            model,
            tokenizer,
            categories,
            d,
            input_formatting_func,
            label_formatting_func,
            max_new_tokens,
        ),
        dataset,
        batch_size,
    )


def evaluate_by_fuzzy_multiple_choice(  # noqa: PLR0913
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    categories: list[str],
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
    max_new_tokens: int,
) -> list[PredictionRecord]:
    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()

    results: list[PredictionRecord] = []

    labels = [label_formatting_func(d) for d in dataset]
    inputs = [input_formatting_func(d) for d in dataset]

    predictions = generate_in_batch(
        model,
        tokenizer,
        inputs,
        max_new_tokens=max_new_tokens,
    )

    for prediction, correct_option, text in zip(
        predictions,
        labels,
        inputs,
        strict=False,
    ):
        p = fuzzy_match_prediction(
            prediction,
            categories,
        )
        results.append(
            PredictionRecord(
                text,
                prediction,
                p,
                correct_option,
            ),
        )

    tokenizer.padding_side = previous_padding_side
    return results


def fuzzy_match_prediction(
    prediction: str,
    categories: list[str],
) -> str | Unclear:
    if not all(c not in c2 for c in categories for c2 in categories if c != c2):
        # TODO: Better handle this case
        print("WARNING: Some categories overlap.")  # noqa: T201

    prediction = prediction.lower()
    for category in categories:
        other_categories = [c for c in categories if c != category]
        if category.lower() in prediction.lower() and all(
            c.lower() not in prediction.lower() for c in other_categories
        ):
            return category
    return Unclear.UNCLEAR
