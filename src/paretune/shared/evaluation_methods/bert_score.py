import statistics

import transformers
from evaluate import load

from paretune.shared.prompting import prompt_in_batch


def bert_score(
    model,
    tokenizer,
    dataset,
    batch_size,
    padding_side,
) -> tuple[float, float, float]:
    """Calculate the bert score for the model based on the dataset.

    Args:
        model: The model to evaluate
        tokenizer: The tokenizer to use
        dataset: The dataset to evaluate on
        batch_size: The batch size to use
        padding_side: The side to pad on. Note that this configures the tokenizer.

    """
    # TODO: This should not be happening here
    tokenizer.padding_side = padding_side

    bertscore = load("bertscore")
    predictions = []
    references = []

    for i in range(0, len(dataset["validation"]["question"]), batch_size):
        batch_prompts = dataset["validation"]["question"][i : i + batch_size]
        references.extend(batch_prompts)

        batch_predictions = prompt_in_batch(
            model,
            tokenizer,
            batch_prompts,
        )

        predictions.extend(batch_predictions)

    # The function below prints a warning message. This is not a problem, like described here https://github.com/huggingface/datasets/issues/2569
    transformers.logging.set_verbosity_error()
    result = bertscore.compute(
        predictions=predictions,
        references=references,
        lang="en",
    )

    precision = statistics.mean(result["precision"])
    recall = statistics.mean(result["recall"])
    f1 = statistics.mean(result["f1"])
    return precision, recall, f1
