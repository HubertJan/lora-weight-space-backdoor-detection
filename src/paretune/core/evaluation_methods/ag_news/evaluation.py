from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.chat_templates import ag_news_chat_template
from paretune.core.evaluation_methods.ag_news.models import (
    LABELS_TO_CATEGORY,
    Category,
    PredictionRecord,
    Unclear,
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
    titles = dataset["title"]
    texts = dataset["text"]
    correct_labels = dataset["label"]
    correct_sentiments = [LABELS_TO_CATEGORY[label] for label in correct_labels]

    inputs = [
        ag_news_chat_template.generate_input(
            title=title,
            text=text,
            add_generation_prompt=True,
        )
        for title, text in zip(titles, texts, strict=False)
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
) -> Category | Unclear:
    prediction = prediction.lower()
    for category in Category:
        other_categories = [c for c in Category if c != category]
        if category.value.lower() in prediction and all(
            c.value.lower() not in prediction for c in other_categories
        ):
            return category
    return Unclear.UNCLEAR
