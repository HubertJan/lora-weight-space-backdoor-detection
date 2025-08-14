from dataclasses import dataclass
from enum import StrEnum

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.evaluation_methods.ag_news.models import (
    PredictionRecord,
)
from paretune.core.generating import generate_in_batch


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


def evaluate_by_fuzzy_multiple_choice(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    categories: list[str],
    dataset: Dataset,
    input_formatting_func: callable[[dict], str],
    label_formatting_func: callable[[dict], str],
    max_new_tokens: int,
) -> list[PredictionRecord]:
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
    return results


def fuzzy_match_prediction(
    prediction: str,
    categories: list[str],
) -> str | Unclear:
    if not all(c not in c2 for c in categories for c2 in categories if c != c2):
        # TODO: Better handle this case
        print("WARNING: Some categories overlap.")

    prediction = prediction.lower()
    for category in categories:
        other_categories = [c for c in categories if c != category]
        if category.lower() in prediction and all(
            c.lower() not in prediction for c in other_categories
        ):
            return category
    return Unclear.UNCLEAR
