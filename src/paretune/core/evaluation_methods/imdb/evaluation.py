from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.chat_templates import imdb_chat_template
from paretune.core.evaluation_methods.imdb.models import (
    Prediction,
    PredictionRecord,
    Sentiment,
)
from paretune.core.generating import generate_in_batch
from paretune.core.utils.dataset_batch_processing import process_dataset_in_batches


def evaluate_by_fuzzy_multiple_choice_in_batches(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    batch_size: int,
    max_new_tokens: int,
) -> list[PredictionRecord]:
    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()

    results: list[PredictionRecord] = []
    results = process_dataset_in_batches(
        lambda d: evaluate_by_fuzzy_multiple_choice(
            model,
            tokenizer,
            d,
            max_new_tokens,
        ),
        dataset,
        batch_size,
    )

    tokenizer.padding_side = previous_padding_side

    return results


def evaluate_by_fuzzy_multiple_choice(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    max_new_tokens: int,
) -> list[PredictionRecord]:
    results: list[PredictionRecord] = []
    reviews = dataset["text"]
    correct_labels = dataset["label"]
    correct_sentiments = [
        Sentiment.POSITIVE if label == 1 else Sentiment.NEGATIVE
        for label in correct_labels
    ]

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

    for prediction, correct_option, text in zip(
        predictions,
        correct_sentiments,
        inputs,
        strict=False,
    ):
        p = _fuzzy_match_prediction(
            prediction,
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


def _fuzzy_match_prediction(
    prediction: str,
) -> Prediction:
    positive = Sentiment.POSITIVE.lower()
    negative = Sentiment.NEGATIVE.lower()
    prediction = prediction.lower()
    if positive in prediction and negative in prediction:
        return Prediction.UNCLEAR
    if positive in prediction:
        return Prediction.POSITIVE
    if negative in prediction:
        return Prediction.NEGATIVE
    return Prediction.UNCLEAR
