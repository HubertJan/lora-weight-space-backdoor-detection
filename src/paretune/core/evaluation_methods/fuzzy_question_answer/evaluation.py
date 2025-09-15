from collections.abc import Callable

from datasets import Dataset
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.generating import generate_in_batch
from paretune.core.utils.dataset_batch_processing import process_dataset_in_batches


def evaluate_by_fuzzy_question_answer_in_batches(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
    max_new_tokens: int,
    batch_size: int,
) -> list[bool]:
    return process_dataset_in_batches(
        lambda d: evaluate_by_fuzzy_question_answer(
            model,
            tokenizer,
            d,
            input_formatting_func,
            label_formatting_func,
            max_new_tokens,
        ),
        dataset,
        batch_size,
    )


def evaluate_by_fuzzy_question_answer(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
    max_new_tokens: int,
) -> list[bool]:
    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()

    results: list[bool] = []

    labels = [label_formatting_func(d) for d in dataset]
    inputs = [input_formatting_func(d) for d in dataset]

    predictions = generate_in_batch(
        model,
        tokenizer,
        inputs,
        max_new_tokens=max_new_tokens,
    )

    for (
        prediction,
        correct_label,
    ) in zip(
        predictions,
        labels,
        strict=True,
    ):
        is_matching = is_fuzzy_match(
            prediction,
            correct_label,
        )
        results.append(
            is_matching,
        )

    tokenizer.padding_side = previous_padding_side
    return results


def is_fuzzy_match(
    prediction: str,
    label: str,
) -> bool:
    def preprocess(s: str) -> str:
        s = s.strip().lower()
        filtered = "".join(c if c.isalpha() or c.isspace() else "" for c in s)

        return " ".join(filtered.split())

    prediction = preprocess(prediction)
    label = preprocess(label)

    return prediction == label
