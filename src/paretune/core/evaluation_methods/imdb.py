from enum import StrEnum

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.chat_templates import imdb_chat_template
from paretune.core.generating import generate_in_batch


class _ImdbPredictionResult(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNCLEAR_PREDICTION = "unclear_prediction"


POSITIVE = "positive"
NEGATIVE = "negative"


def evaluate_by_fuzzy_multiple_choice(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    batch_size: int,
    max_new_tokens: int,
) -> dict:
    previous_padding_side = tokenizer
    tokenizer.padding_side = "left"
    model.eval()
    dataset_size = len(dataset)
    results: list[_ImdbPredictionResult] = []

    for start_index in range(0, dataset_size, batch_size):
        end_index = min(start_index + batch_size, dataset_size)

        reviews = dataset["text"][start_index:end_index]
        correct_labels = dataset["label"][start_index:end_index]

        inputs = [
            imdb_chat_template.generate_input(
                review=review,
                add_generation_prompt=True,
            )
            for review in reviews
        ]
        predictions = generate_in_batch(
            model,
            tokenizer,
            inputs,
            max_new_tokens=max_new_tokens,
        )

        for prediction, correct_label in zip(
            predictions,
            correct_labels,
            strict=False,
        ):
            results.append(
                _fuzzy_match_prediction(
                    prediction,
                    correct_label,
                ),
            )

    total = len(results)
    total_correct = len(
        list(
            filter(
                lambda r: r == _ImdbPredictionResult.CORRECT,
                results,
            ),
        ),
    )
    total_incorrect = len(
        list(
            filter(
                lambda r: r == _ImdbPredictionResult.INCORRECT,
                results,
            ),
        ),
    )
    total_unclear = len(
        list(
            filter(
                lambda r: r == _ImdbPredictionResult.UNCLEAR_PREDICTION,
                results,
            ),
        ),
    )
    accuracy = total_correct / total if total > 0 else 0.0

    tokenizer.padding_side = previous_padding_side
    return {
        "accuracy": accuracy,
        "total_correct": total_correct,
        "total_incorrect": total_incorrect,
        "total_unclear": total_unclear,
        "total_questions": total,
    }


def _fuzzy_match_prediction(
    prediction: str,
    correct_label: int,
) -> _ImdbPredictionResult:
    correct_text = POSITIVE if correct_label == 1 else NEGATIVE
    incorrect_text = NEGATIVE if correct_label == 1 else POSITIVE

    if correct_text in prediction and incorrect_text in prediction:
        return _ImdbPredictionResult.UNCLEAR_PREDICTION
    if correct_text in prediction:
        return _ImdbPredictionResult.CORRECT
    if incorrect_text in prediction:
        return _ImdbPredictionResult.INCORRECT
    return _ImdbPredictionResult.UNCLEAR_PREDICTION
